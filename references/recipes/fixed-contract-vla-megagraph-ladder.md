---
id: fixed-contract-vla-megagraph-ladder
op: e2e.pipeline
technique: staged-execution-graph-boundary-ladder
bottleneck: launch-overhead
hardware: NVIDIA sm_100 (Blackwell); decision procedure transfers to Apple Silicon unified-memory GPU (M4-class)
regime: fixed-shape B=1 vision-language-action (VLA) / flow-matching pipeline (10-step iterative action denoiser + dual-camera vision encoder)
verdict: WIN
effect: Staged host-boundary compression cut total call latency from 684.92 to 80.21 ms (8.54x trajectory) across paired steps (-8.75%, -71.71%, -31.32%, -32.42%, -5.88%), while merging the final two graphs into one 19,839-node graph regressed +2.27% and stopped.
model-scope: fixed-shape VLA, diffusion, and flow-matching pipelines with heavy host orchestration
preconditions: Static input/output shape contract; persistent fixed device addresses; zero hot-path host scalar reads; race-free capture-safe indexing
failure-modes: Capturing before fixing underlying SMEM races bakes nondeterminism into replay; merging two large graphs into a single ~20K-node graph can increase replay overhead beyond the single boundary removed; summing millisecond deltas across separate benchmark epochs misattributes gains
---

## Hardware & Mathematical Mechanism
When an iterative fixed-shape pipeline dispatches tens of thousands of tiny kernels (`~25,886` launches), wall-clock latency is dominated by host dispatch and synchronization gaps (`t_wall - t_GPU_busy`) rather than SM compute:
$$t_{\text{wall}} = t_{\text{GPU\_busy}} + t_{\text{host\_gap}}$$
Compressing execution boundaries in staged increments converts host-gap latency into near-zero hardware replay overhead until GPU busy approaches `~90%` of wall time, at which point further graph coarsening hits diminishing or negative returns because launching a single monolithic graph with `~20,000` nodes incurs larger driver/scheduler instantiation overhead than two medium graphs.

Measured paired stages on `sm_100` (each row paired against its own same-epoch baseline; do not sum ms across epochs):

| Stage | Baseline | Candidate | Paired Delta | Mechanism |
|---|---:|---:|---:|---|
| 1. Fuse repeated small RMSNorms | 595.250 ms | 543.195 ms | -8.75% | Cuts small-grid launches & intermediate traffic |
| 2. Capture repeated action suffix graph | 669.384 ms | 189.405 ms | -71.705% | Host-gap removal (wall `-55.3 ms` vs GPU busy `-1.75 ms` on suffix) |
| 3. Flatten full 10-step action graph | 176.533 ms | 121.243 ms | -31.320% | Eliminates inter-step host loop overhead |
| 4. Capture fixed vision tower sibling graph | 125.135 ms | 84.565 ms | -32.421% | Wall `-40.6 ms` vs GPU busy `-0.55 ms` |
| 5. Certified prepared device-input boundary | 85.221 ms | 80.212 ms | -5.877% | Removes residual D2H scalar sync (GPU busy `72.09 / 80.21 ms` = `90%`) |
| 6. Merge 1,071 + 18,719 nodes into 1 graph | 80.051 ms | 81.865 ms | +2.266% (STOP) | Device timeline `-0.176 ms`, replay overhead `+1.814 ms` |

**Cross-architecture transfer (Apple Silicon M4-class, 2B BF16 decoder):** Applying the same incremental boundary ladder to capture/compile an explicit-state decoder block body yielded a reproducible `~2.0%` wall reduction (`1655.8 -> 1621.7 ms`; independent replication `1637.9 -> 1605.1 ms`), while confirming that a single compiled graph boundary does not automatically guarantee operator fusion or fewer physical GPU launches.

## Actionable Rule
Follow the staged boundary ladder instead of jumping directly to a single monolithic graph:
1. Fuse repetitive tiny elementwise/normalization kernels first.
2. Audit and fix shared-memory/indexing data races before enabling graph capture.
3. Make buffer addresses and loop indices device-resident and capture-safe; capture the innermost repeated suffix first.
4. Coarsen one boundary at a time (full iterative body -> upstream fixed encoder -> prepared host/device boundary), measuring `t_wall` vs `t_GPU_busy` at each rung.
5. **Stop coarsening** as soon as GPU busy approaches `~90%` of wall time or a paired merge regresses; pivot to device arithmetic profiling thereafter.

## Verification & Falsifier
- Measure both `t_wall` and `t_GPU_busy` via `nsys` at every rung: host-boundary wins appear as large `t_wall` drops with near-zero `t_GPU_busy` change.
- Run `compute-sanitizer --tool racecheck` before capture to ensure no latent SMEM races (e.g., rotary-position kernels) are hidden by replay timing.
- Require counterbalanced paired A/B timing plus end-to-end output oracle and negative-control checks at every rung.

## Pitfalls
- Treating "1 graph launch" as an optimization objective ignores large-graph replay overhead (`19,839` nodes regressed `+1.814 ms` over two graphs).
- Replacing a D2H scalar sync with a poorly placed host staging step can merely move synchronization earlier without reducing wall time.
- Adding millisecond deltas across non-contiguous epochs produces invalid attribution because baseline environments drift between stages.
