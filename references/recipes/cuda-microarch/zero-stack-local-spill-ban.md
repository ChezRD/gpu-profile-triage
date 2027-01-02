---
id: zero-stack-local-spill-ban
op: cuda.kernel
technique: zero-register-spill-enforcement
bottleneck: register-pressure
hardware: NVIDIA GPU (sm_61..sm_121a)
regime: compute-bound and bandwidth-bound custom CUDA kernels (GEMM, attention, quantized decode/prefill)
verdict: WIN
effect: Enforcing STACK == 0 B and LOCAL == 0 B eliminates local-memory spill traffic (STL/LDL) to L1/L2/DRAM, preventing severe pipeline stalls and throughput collapse in inner loops
model-scope: any
preconditions: kernel hot loop register footprint fits within per-thread hardware register budget at target occupancy (e.g. <= 128 or <= 255 regs/thread depending on CTA size)
failure-modes: runtime-indexed thread-local arrays forcing compiler local-memory allocation; over-constrained __launch_bounds__ triggering silent spills; unrolled accumulator arrays exceeding 255 registers/thread
---

## Hardware & Mathematical Mechanism

GPU register files have terabytes-per-second aggregate bandwidth and single-cycle operand delivery. Whenever a kernel exceeds its per-thread register cap (either the hardware limit of `255` 32-bit registers/thread or a tighter cap imposed by `__launch_bounds__` / `-maxrregcount`), or indexes a thread-local array with a non-compile-time constant, the compiler spills registers to thread-private **local memory** (`STL`/`LDL` SASS instructions).

Local memory physically resides in DRAM cached by L1/L2:
- Every spilled operand converts a 0-cycle register read into a multi-cycle L1 hit (`~30 cycles`) or L2/DRAM transaction (`~200-400 cycles`), injecting MIO and long-scoreboard stalls directly into the inner K-loop.
- Register spills also inflate L1 cache pressure, evicting useful global/weight lines and creating cascading bandwidth amplification.

## Actionable Rule

1. Enforce a hard invariant of **`STACK == 0 B`** and **`LOCAL == 0 B`** (`0` spill stores, `0` spill loads) on every hot kernel.
2. Eliminate runtime-indexed thread-local arrays by fully unrolling fixed-bound loops (`#pragma unroll`), packing small LUTs into bitfields/warp shuffles, or staging dynamic tables in shared memory (SMEM).
3. Match `__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)` to the true live register peak rather than forcing high occupancy at the expense of spills — a lower-occupancy zero-spill kernel routinely outperforms a higher-occupancy spilling kernel.
4. Shrink peak register liveness by re-materializing cheap address offsets, narrowing accumulator lifetimes, or reducing tile dimensions (`BM/BN/BK`) before accepting any spill.

## Verification & Falsifier

- Run `cuobjdump --dump-resource-usage <cubin>` (or `ptxas -v`) and assert `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`.
- Inspect live-register peaks per basic block with `nvdisasm --print-life-ranges <cubin>` to locate exact spill triggers.
- Confirm `local_spill_insts == 0` and zero `STL`/`LDL` instructions in `ncu` profiling; falsify any register-cap change that introduces non-zero local memory transactions.

## Pitfalls

- Setting an aggressive `-maxrregcount` or `minBlocksPerMultiprocessor` to boost theoretical occupancy often backfires catastrophically by inserting hidden spills inside the inner loop.
- Struct/array local variables indexed by a loop variable that the compiler fails to unroll silently allocate a full stack frame even when total register usage is well below `255`.
