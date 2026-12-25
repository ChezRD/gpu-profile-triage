---
id: torch-compile-fusion-reopens-graph-replay-stop
op: e2e.pipeline
technique: compiler-epilogue-and-pointwise-fusion
bottleneck: compute-bound
hardware: NVIDIA sm_87 (Ampere) / NVIDIA sm_100 (Blackwell) / Apple Silicon unified-memory GPU
regime: fixed-shape large-M prefill or dense transformer forward stages where GPU graph replay alone showed ~1.0x
verdict: WIN
effect: Compiler kernel fusion attacks memory/epilogue traffic orthogonal to GPU graph replay: a compute-bound sm_87 stage that stalled at 1.03x under graph replay sped up 12-15% (277 -> 237 ms; e2e 450.8 -> 414.4 / 383.9 ms), and an sm_100 postfix dropped 10.07% (52.44 -> 47.16 ms, -1,503 child launches).
model-scope: dense transformers, vision encoders, and fixed-shape action/postfix heads with fusible pointwise/norm/RoPE ops
preconditions: Prior GPU graph replay showed ~1.0x because launch gaps were hidden behind large GEMMs; stage contains fusible non-GEMM work (RMSNorm, activations, residuals, RoPE) and runs on fixed shapes; numerical acceptance budget accommodates FP32-intermediate fusion drift (~3.9e-3..7.8e-3 relerr).
failure-modes: Automatic graph capture skips stages that mutate captured KV inputs in place (fusion still runs); compiling an unrolled multi-step loop (e.g. 10x / 180 layers) hangs compiler lowering; whole-service compilation across hybrid TP2 decode graph ladders can trigger illegal memory accesses during capture; silent compiler fallback to eager masks zero fusion.
---

## Hardware & Mathematical Mechanism

GPU graph capture/replay and compiler kernel fusion optimize **strictly orthogonal bottlenecks**:

```text
GPU Graph Replay:  eliminates CPU launch & inter-kernel idle gaps   (runs IDENTICAL kernels & DRAM traffic)
Compiler Fusion:   merges norm / act / residual / RoPE / epilogues  (cuts global memory traffic & kernel count)
```

On a large-`M` transformer stage (`M = 968` on `sm_87`), big GEMMs already hide CPU launch latency, so GPU graph replay yields only `~1.03x` and makes the stage appear "compute-bound." Compiler fusion nevertheless lowered the stage into `130-147` fused kernels, eliminating redundant global-memory round-trips for pointwise/norm/RoPE ops:

| Hardware & Stage | Graph Replay Only | Compiler Fusion Result | Notes |
| --- | --- | --- | --- |
| `sm_87`, `M=968` transformer prefix | `1.03x` (stopped) | `277 -> 237 ms` (`-14.4%`); e2e `450.8 -> 414.4` / `383.9 ms` | `relerr 3.91e-3` (1 stage), `7.81e-3` (2 stages) |
| `sm_100`, fixed-shape action postfix | Baseline graph | `52.44 -> 47.16 ms` (`-10.07%`) | `-1,503` graph-child launches eliminated |
| Apple Silicon unified-memory GPU, decoder block | N/A | `+2.00..2.06%` e2e | Bounded block-level compiler optimization |

**Numerical drift stacking:** Keeping intermediates in `FP32` registers across fused pointwise ops removes per-op `BF16` roundings and introduces relative error against an unfused `BF16` reference that stacks linearly across stages and attention backends:
- Compiled prefix + reordered memory-efficient attention (`4.4e-3` base): `5.9e-3` total `relerr`.
- Compiled prefix + exact-order attention (`0.0` base): `3.91e-3` total `relerr` (actually *tighter* than uncompiled reordered attention).
- Adding a second compiled denoising stage stacked total `relerr` to `7.81e-3`.

## Actionable Rule

1. Never treat a `~1.0x` GPU graph-replay measurement as proof that a stage cannot be accelerated; test compiler fusion separately to attack pointwise/norm/epilogue memory traffic.
2. Always compile the **single repeated step/block** (never an unrolled multi-step loop such as a 10-step / 180-layer denoiser, which causes combinatorial compiler-lowering hangs) and reuse the compiled step inside the loop.
3. Verify compiler counters (`generated_kernel_count > 0`, `graph_breaks == 0`) to guarantee fusion actually fired rather than silently falling back to eager execution.
4. Budget relative-error stacking per stage: pair compiled stages with exact-order attention when tight accuracy budgets apply, and keep capture-unsafe stages on explicit manual graph replay.

## Verification & Falsifier

- Confirm fused kernel generation count (`> 0`), zero graph breaks, and reduced total kernel count / `dram__bytes.sum` in `nsys` / `ncu`.
- Measure `relerr` per stage individually and composed end-to-end; verify zero illegal memory accesses under `compute-sanitizer` when combining compiled regions with GPU graph capture.
- Falsifier: if compiled code silently falls back to eager (unsupported SM target or graph break) or if whole-stack compilation triggers illegal memory accesses during TP2 decode graph capture, restrict compilation strictly to verified capture-safe single-stage boundaries.

## Pitfalls

- Stages that mutate an external input buffer in place (e.g., copying into a persistent KV cache) disqualify automatic compiler graph wrapping, leaving fusion-only execution; read-only stages (such as denoise steps reading fixed KV) remain graph-capturable.
- Do not generalize single-stage fusion blindly to a full multi-GPU TP2 hybrid serving stack without validating capture safety across every batch size in the graph ladder (clamping max batch size alone did not cure capture-time illegal memory accesses on a TP2 hybrid stack).
- Autograd-disabled inference-only tensor modes can conflict with compiler tracing wrappers; allocate persistent inputs/buffers as standard read-only non-autograd tensors during compilation.
