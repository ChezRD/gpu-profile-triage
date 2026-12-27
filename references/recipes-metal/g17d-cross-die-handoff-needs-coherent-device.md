---
id: g17d-cross-die-handoff-needs-coherent-device
op: e2e.pipeline
technique: dual-die-coherent-device-persistent-kernel
bottleneck: coherence-and-sync
hardware: Apple Silicon dual-die unified-memory GPU (M5 Ultra, 80-core, two dies, 96 GB)
regime: single-dispatch persistent/resident kernels where threadgroups exchange activations or flags via device memory (B=1 decode)
verdict: CONDITIONAL
effect: Within a single dispatch on a dual-die GPU, plain or volatile stores are invisible across dies even after device fences and grid barriers (256,000/512,000 checks stale at G=160); qualifying BOTH writer and reader pointers with `device coherent(device)` yields 0/512,000 errors and bit-exact 40-step GEMV chains, but in-kernel barriers cost 1.4-1.9 us (comparable to dependent dispatches, yielding only -3% to -16% on a 10.6 MB GEMV chain).
model-scope: any model using persistent megakernels, cross-threadgroup reductions, or in-kernel grid barriers
preconditions: Multi-die unified-memory GPU presenting two dies with separate caches as one logical device; threadgroups communicate through shared device memory within a single dispatch.
failure-modes: Qualifying only the writer (coherent/atomic store + plain load) passes single-word tests but serves stale cache lines on bulk reads; testing with G <= 8 threadgroups fits on one die and masks cross-die incoherence; treating barrier completion as proof of data visibility; assuming a persistent megakernel automatically beats dependent dispatches; under-sizing grid width (32-64 groups reaches only 400-630 GB/s vs 950-1050 GB/s at 160-640 groups).
---

## Hardware & Mathematical Mechanism

On a dual-die unified-memory GPU, each die maintains private L1/L2 caches that are hardware-coherent across **dispatch boundaries**, but **not** automatically coherent for plain or `volatile` device stores within a **single** persistent dispatch. Even after executing `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)` on both sides of a completed global atomic grid barrier, threadgroups on Die B continue reading stale pre-dispatch cache lines written by Die A (`256,000` of `512,000` cross-group checks stale at $G=160$, splitting exactly 50/50 across the two dies).

Threadgroup-to-die placement is deterministic for a given `(grid_size, group_id)`—alternating in stripes of `4` (`G=16`), `8/4` (`G=80`), and `12/8` (`G=160`). Device atomics are cross-die coherent, and applying the shader memory qualifier `device coherent(device) T*` to **both** writer and reader pointers restores full cache coherence (`0 / 512,000` errors; bit-exact 40-step resident GEMV chain).

### Performance Economics of Persistent Dispatch on Dual-Die Hardware

Correct cross-die coherence does not automatically beat sequential dependent dispatches:
- **In-kernel grid barrier latency:** `1.4–1.9 us` (`16–128` threadgroups), nearly equal to a hardware dependent-dispatch boundary.
- **Small broadcast activations (`4.5 / 13.5 / 54 KB`):** Resident coherent handoff medians sit within `±30%` of dependent dispatches with higher variance.
- **Chained `10.6 MB` GEMV (`144 / 216 / 288` groups):** Resident sequential cuts per-step time from `19.3 / 18.7 / 20.4 us` to `16.1 / 17.9 / 19.9 us` (`-3%` to `-16%`).
- **Register prefetching across the barrier:** Prefetching next-step weights into registers before the barrier **regresses** latency due to register pressure.
- **DRAM bandwidth saturation (`510 MB` stream):** Reaching `950–1050 GB/s` requires `160–640` threadgroups $\times 256$ threads; smaller single-die team sizes (`32–64` groups) stall at `400–630 GB/s`.

## Actionable Rule

1. Validate cross-die visibility with a multi-phase bulk buffer test at $G \ge 16$ threadgroups (spanning both dies) before writing any persistent kernel; never rely on small-grid ($G \le 8$) or barrier-only tests.
2. Qualify every cross-threadgroup device exchange pointer with `device coherent(device)` on **both** producer and consumer sides (or use relaxed device atomics on both sides).
3. Benchmark a coherent resident handoff directly against dependent dispatches at the real activation size; commit to a megakernel only when genuine compute/memory overlap (not mere dispatch-gap removal) pays for coherence overhead.
4. Size persistent grids to `>= 160` threadgroups to saturate dual-die memory controllers.

## Verification & Falsifier

- Run a phase-tagged cross-group ping-pong bulk memory test across `G = 16, 80, 160` threadgroups and verify `0` stale reads across all `(writer_tg, reader_tg)` pairs.
- Verify bit-exact output equality of a multi-step chained GEMV resident kernel against sequential dependent dispatches, then compare median latency and DRAM throughput (`GB/s`).

## Pitfalls

- Single-die GPUs pass plain-store persistent kernels bit-exactly, causing code developed on single-die hardware to fail silently on dual-die Ultra-class silicon from the first cross-die layer.
- Qualifying only the writer side passes single-word flag handoffs while silently serving stale cache lines when a reader reloads a bulk scratch buffer.
- Copying small per-layer team sizes (`32–64` groups) from single-die designs leaves half the dual-die memory bandwidth unused.
