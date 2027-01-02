---
id: projection-weight-fusion
op: gemm.projection
technique: sibling-projection-weight-concatenation-and-regime-split
bottleneck: launch-overhead
hardware: NVIDIA sm_89 (Ada), NVIDIA sm_100 (Blackwell), Apple Silicon unified-memory GPU (M4)
regime: small-M decode (M=1..8) vs large-M prefill (N=B*T up to 8192) with downstream per-head RMSNorm
verdict: CONDITIONAL
effect: Fusing sibling projections (Q/K/V, gate/up) or batching M=1->M=8 GEMVs speeds small-M NVIDIA paths (decode ~1.19x, M=8 GEMV 4.24x / -9.13% TTFT), but FLIPS NEGATIVE at large prefill M when strided QKV splits feed per-head RMSNorm (splitting back into 3 contiguous GEMMs saves 5.2% e2e by cutting a 5.86 ms copy to 1.59 ms) and regresses -0.37% to -1.16% on Apple M4 unified-memory decode.
model-scope: dense and hybrid transformers with sibling Q/K/V and gate/up projections
preconditions: Workload is in a launch- or memory-bound small-M regime where fewer wider GEMMs amortize dispatch and improve tile utilization; downstream consumers accept strided views without triggering hidden contiguous copies; accuracy is verified against unfused reference projections.
failure-modes: Changing GEMM N (weight concat) or M (row batching) selects a different BF16 accumulation tile schedule, breaking bit-exactness (e.g., 329/768 values shifted at M=8); feeding strided fused-QKV slices to per-head RMSNorm forces a large contiguous copy (5.86 ms / 60 ms); popping original weights breaks unfused prefill/reference consumers or forces weight duplication (+234.9 MB); assuming NVIDIA small-M fusion wins transfer to Apple M4 unified-memory GPUs.
---

## Hardware & Mathematical Mechanism

Concatenating sibling weight matrices along output rows ($W_{\text{QKV}} = [W_Q; W_K; W_V]$, $W_{\text{GU}} = [W_{\text{gate}}; W_{\text{up}}]$) collapses 5 GEMMs per layer into 2 (`180 -> 72` across 36 layers). Whether this wins or loses depends on the interaction of **matrix shape (`M`)**, **downstream memory layout**, and **target GPU architecture**:

| Regime & Hardware | Strategy | Measured Effect | Governing Physics |
| --- | --- | --- | --- |
| NVIDIA decode (`M=1..8`) | Fuse `QKV` + `gate_up` | `21.25 -> ~18 ms/tok` (`~1.19x`) | Launch- & weight-overhead bound; wider `N` amortizes dispatch and improves SM fill |
| `sm_89` prefill (`8x [1,5120]x[96,5120]^T`) | Batch `8` GEMVs $\rightarrow$ one `M=8` GEMM | `40.26 -> 9.50 us` (`4.24x` op; TTFT `2.036 -> 1.850 s`, `-9.13%`) | Eliminates `8x` weight reload and launch tax (`98.4%` realization of `0.189 s` projection) |
| `sm_100` batched prefill (`N=8192`) + per-head `Q/K-RMSNorm` | **SPLIT** fused QKV back into 3 contiguous GEMMs | `-5.2%` e2e (`B16x512`: `58.6 -> 55.5 ms`; `B64x128`: `60.3 -> 56.4 ms`) | Fused `(N, q+2kv)` split yields strided views; per-head norm forces `5.86 ms` copy (`-> 1.59 ms` split) |
| Apple M4 BF16 `B=1` decode (`gate/up`, `QKV`) | Fuse sibling GEMMs | `-1.16%` / `-1.10%` / `-0.37%` regression; `+45.6 / +234.9 MB` peak RAM | Wider vendor GEMM fails to offset split/layout consumer + extra weight retention |
| Apple M4 affine-Q4 diffusion MLP | Pack `gate/proj` (split or leading-axis plane) | Neutral/slower (`208.6–210.1 vs 202.2 s`; `482.6 vs 463.6 s`) | Compute-saturated large M; packing/layout yields no net GPU savings |

### BF16 Accumulation Non-Associativity

Although $X [W_Q; W_K; W_V]^\top = [X W_Q^\top, X W_K^\top, X W_V^\top]$ in exact real arithmetic, changing GEMM `N` or `M` causes vendor GEMM libraries to select different K-split / MMA tile schedules. On `sm_89`, widening `M=1 -> M=8` altered `329/768` BF16 output elements (while keeping `cos >= 0.999996`, `rel-L2 <= 0.0028`, and 100% identical end-to-end greedy tokens); on `sm_100`, fusing `N` shifted teacher-forced top-1 agreement by 1 token.

## Actionable Rule

1. **Regime- and consumer-split dispatch:** Store weights once in a concatenated contiguous buffer and expose **zero-copy row views** (`W_q`, `W_k`, `W_v`) without duplicating memory:
   - Use the **fused** GEMM for launch/memory-bound small-M decode (`M <= 8`).
   - Use the **split contiguous** row-view GEMMs for large-M prefill whenever a downstream per-head norm/RoPE requires contiguous `(N, H, D)` inputs.
2. Never assume algebraic weight concatenation is bit-exact in BF16/FP16; validate every fused shape against an unfused reference on end-to-end top-1/greedy accuracy.
3. Measure the **complete producer + split + downstream consumer** subgraph on the target GPU architecture; do not extrapolate NVIDIA small-M wins to unified-memory GPUs.

## Verification & Falsifier

- Profile prefill with `nsys`/`ncu` and check for `copy` / `contiguous` kernels immediately following fused `QKV` splits; any copy exceeding `~1%` of step time signals a strided-consumer penalty that splitting eliminates.
- Verify peak VRAM/RAM delta is `~0 B` (confirming zero-copy views rather than duplicate weight storage) and confirm end-to-end numerical parity on the exact target shapes.

## Pitfalls

- Deleting original weight slices when fusing breaks unfused reference testing and forces split prefill paths to duplicate weights (`+234.9 MB`).
- Assuming a fused QK-norm+RoPE kernel automatically solves the strided-QKV copy—in-place fused norm+RoPE kernels can suffer precision blowups (`max_err ~ 1.0` on prefill K heads) if not validated numerically.
- Timing only the isolated wider GEMM hides downstream strided-slice materialization copies and layout conversions.
