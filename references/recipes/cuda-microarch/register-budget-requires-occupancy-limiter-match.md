---
id: register-budget-requires-occupancy-limiter-match
op: cuda.kernel
technique: occupancy-limiter-gated-register-capping
bottleneck: register-pressure
hardware: NVIDIA sm_100 (Blackwell), NVIDIA sm_89 (Ada), CUDA 12.8-13.2
regime: CUDA-core and Tensor Core kernels under -maxrregcount or __launch_bounds__ tuning
verdict: CONDITIONAL
effect: Register capping won -20.8% on a memory-bound kernel at r32 and fixed a 42% RMSNorm compiler cliff via __launch_bounds__, yet moved <=0.5% (+/-0.31%) when occupancy was already thread/SMEM/TMEM-limited or natural usage was below the cap.
model-scope: any
preconditions: Natural register count exceeds proposed cap; register file is the active occupancy limiter; additional resident warps hide a measured memory or scoreboard stall; capped SASS changes without destructive local-memory spills
failure-modes: Existing __launch_bounds__ overrides external -maxrregcount producing byte-identical SASS; capping a thread-, SMEM-, or TMEM-limited kernel adds spills or cuts unrolling for zero occupancy gain; holding a 128-FP32 recurrent state column per thread hits the 255-register ceiling + 104 B stack spill on sm_89
---

## Hardware & Mathematical Mechanism
SM warp occupancy is bounded by the minimum across all hardware resource ceilings:
$$O_{\text{active}} = \min\!\left(O_{\text{threads/SM}},\; O_{\text{blocks/SM}},\; O_{\text{SMEM}},\; O_{\text{TMEM}},\; O_{\text{regs}}(R_{\text{thread}})\right)$$
Lowering $R_{\text{thread}}$ via `-maxrregcount` or `__launch_bounds__` can increase $O_{\text{active}}$ **only** when $O_{\text{regs}}$ is strictly the binding minimum **and** the kernel's dominant stall is latency-hiding (DRAM/scoreboard stalls) rather than compute or TMA arrival throughput.

Three failure regimes make register sweeps strictly no-ops or regressions:
1. **Construction-closed:** an in-source `__launch_bounds__` already enforces a tighter ceiling, so passing `-maxrregcount` emits byte-identical SASS.
2. **Natural-pressure-closed:** the compiler naturally allocates fewer registers than the cap (e.g., `30` registers naturally -> sweep within `+/-0.31%`).
3. **Limiter-mismatch:** occupancy is constrained by threads/SM, shared memory, TMEM (e.g., `sm_100` `REG120/TMEM64/grid148` improved an isolated GEMM `+1.81%` yet regressed the full MoE graph `-0.0345%`), or small grid wave count.

Conversely, when a kernel is genuinely register-limited and memory-latency bound, crossing an occupancy step delivers major gains (`-20.8%` at `r32`, and removing a `42%` toolchain regression cliff on RMSNorm via explicit `__launch_bounds__`). Similarly, static register auditing catches broken residency designs before GPU execution: attempting to keep a `128`-FP32 recurrent-state column live per thread on `sm_89` jumped compilation from `38` registers / `0 B` stack to `255` registers / `104 B` local stack spill, immediately invalidating the claimed on-chip residency mechanism.

## Actionable Rule
Run a two-stage static + hardware-counter gate **before** benchmarking any register sweep:
1. **Static compiler gate (`ptxas -v` / `cuobjdump` / `nvdisasm`):** confirm (a) natural register count `> proposed cap`, (b) byte-normalized SASS hash actually changes, and (c) local-memory frame size (`0 B` target) and `LDL`/`STL` spill instructions remain acceptable. Stop immediately without running GPU benchmarks if a state-residency transform creates a stack frame (`> 0 B`).
2. **Profiler limiter gate (`ncu`):** verify `launch__occupancy_limit_registers` is the active occupancy limiter AND warp stall metrics show recoverable memory/long-scoreboard latency stalls.
3. Tune register caps per specific `(kernel, shape, toolchain)` tuple; never promote a global `-maxrregcount` (`r32`, `r80`) or universal `__launch_bounds__` across unrelated kernels.

## Verification & Falsifier
- Record `nvcc`/`ptxas` version, exact flags, `REG` count, `STACK`/spill bytes, cubin hash, and SASS fingerprint alongside `ncu` occupancy limiters and counterbalanced end-to-end graph timing.
- Falsifier: if the capped cubin produces identical SASS, spills to local memory (`> 0 B` stack on a residency kernel), or `launch__occupancy_limit_registers` is not the active limiter, abort the sweep.

## Pitfalls
- Isolated single-kernel gains under tight register/TMEM tuples (e.g., `+1.81%` standalone GEMM) can vanish or regress (`-0.0345%`) inside a full captured graph due to wave/occupancy interactions.
- TMA/UMMA warp-specialized kernels (`sm_90`/`sm_100`) manage register allocation dynamically across producer/consumer warpgroups (`setmaxnreg`); static `-maxrregcount` tuning rules for CUDA-core kernels do not transfer directly.
