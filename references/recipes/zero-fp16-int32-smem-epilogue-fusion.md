---
id: zero-fp16-int32-smem-epilogue-fusion
op: elementwise.epilogue
technique: register-and-smem-epilogue-fusion
bottleneck: memory-bandwidth
hardware: NVIDIA GPU (sm_80-sm_120, Tensor Core IMMA)
regime: quantized GEMM, SwiGLU FFN, QKV projection, residual add, and vocabulary head argmax/top-k
verdict: WIN
effect: Fusing activation (SiLU*up), residual addition, per-group requantization, and argmax/top-k directly from INT32 Tensor Core accumulators through XOR-swizzled shared memory eliminates intermediate FP16/FP32 global DRAM round-trips, cutting epilogue DRAM traffic by 4x-30x.
model-scope: quantized dense GQA decoder, hybrid linear-attention decoder, or MoE
preconditions: GEMM core accumulates in INT32 registers (e.g. IMMA.16832.S8); epilogue fits within per-CTA register and shared memory budgets without local spills; XOR-swizzled SMEM layout eliminates 32-way bank conflicts
failure-modes: materializing intermediate FP16/FP32 activations to global memory between GEMM and activation/quantization multiplies epilogue bandwidth 4x-30x and introduces kernel launch boundaries; exceeding register budget triggers local-memory spills that negate bandwidth savings
---

## Hardware & Mathematical Mechanism
In a quantized layer, an unfused pipeline writes `INT32 -> FP16/FP32` GEMM outputs to global DRAM ($2\text{--}4\text{ B/elem}$), launches a separate elementwise/requantization kernel that reads those floats back from DRAM, applies activation/residual/scaling, and writes packed INT8/INT4 ($0.5\text{--}1\text{ B/elem}$). That unnecessary DRAM round-trip amplifies epilogue memory traffic by:
$$\frac{B_{\text{unfused}}}{B_{\text{fused}}} = \frac{2 b_{\text{fp}} + b_{\text{quant}}}{b_{\text{quant}}} \in [5\times, 17\times] \quad (\text{up to } 30\times \text{ for argmax/top-k})$$
Because Tensor Core `IMMA.16832.S8` instructions leave finished tile accumulators in per-thread `int32` registers, the entire epilogue can execute before touching DRAM:
1. Stage/exchange `int32` fragments through XOR-swizzled shared memory (`addr ^ (row << shift)`) with zero bank conflicts.
2. Compute fused nonlinearities directly on-chip: `SiLU(g) * u` via 3-instruction `tanh.approx` or a 256-entry `__shared__ int16_t` lookup table, residual accumulation (`res += out`), or warp/CTA `argmax`/`top-k` reduction.
3. Quantize to `[-127, 127]` with per-group E8M0 / power-of-2 scales and pack four `int8` lanes into one `uint32_t` via `prmt.b32` / `__byte_perm` before a single coalesced 128-bit global store.
4. Where FP32-grade GEMM/recurrence precision is required on INT8 hardware, decompose operands via Ozaki-2 (`3x IMMA.S8`), Ozaki-3 (`6x IMMA.S8`), or Chinese Remainder Theorem (CRT) mantissa slicing on `IMMA.16832.S8` while keeping the same fused epilogue.

## Actionable Rule
1. Never materialize intermediate `half*` or `float*` buffers to global memory between a quantized GEMM and its activation, residual add, requantization, or argmax consumer.
2. Consume `int32` Tensor Core accumulators in registers / XOR-swizzled SMEM, compute fused activation + group scale + `prmt.b32` packing on-chip, and write only the final packed quantized tensor or scalar token ID to global memory.
3. Enforce zero register spills (`0 B` stack/local frame) across the fused epilogue.

## Verification & Falsifier
- Inspect compiled SASS with `cuobjdump --dump-resource-usage` and `nvdisasm` to verify `0 B` stack/local spills (`LDL`/`STL` count == 0) and absence of intermediate FP16/FP32 global stores (`STG`).
- Audit static memory traffic with `ncu` (`dram__bytes_write.sum`) and verify numerical parity against an `FP64` reference implementation.

## Pitfalls
- Omitting XOR swizzling on SMEM staging tiles causes 4-way to 32-way shared-memory bank conflicts during epilogue transpose/reduction, stalling MIO queues.
- Over-unrolling epilogue scaling loops can spike register pressure past the occupancy cliff and silently introduce `STL`/`LDL` local spills.
