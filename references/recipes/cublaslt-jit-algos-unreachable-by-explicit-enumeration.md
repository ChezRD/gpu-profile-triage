---
id: cublaslt-jit-algos-unreachable-by-explicit-enumeration
op: gemm.projection
technique: kernel-substitution
bottleneck: scheduling
hardware: NVIDIA sm_100 (Blackwell)
regime: small-M FP16 GEMM (M=144, K/N in 1024-4096, FP32 accumulation) comparing heuristic selection vs explicit algorithm ID enumeration in vendor GEMM library
verdict: ANTI
effect: Explicit algorithm ID enumeration only exposes legacy static kernels (IDs 16, 21, 23, 24) and cannot construct the JIT-compiled nvjet family (algo_id=66) chosen by the heuristic; all 2,760 explicit tile/stage/cluster/split-K configs ran 1.6-2.3x slower (0.437x-0.613x of incumbent), and 8% of split-K=1 configs still broke bit-exactness.
model-scope: any
preconditions: Blackwell sm_100 vendor GEMM library whose default heuristic dispatches JIT-compiled nvjet kernels; candidate search relies on explicit algorithm ID enumeration and attribute sweeps
failure-modes: mistaking a small enumerable algorithm ID list for a small kernel space when JIT kernels are hidden behind the heuristic API; assuming split-K=1 guarantees bit-exactness across algorithm families (8% of explicit split-K=1 points drifted by 1 FP16 ULP)
---

## Hardware & Mathematical Mechanism
On `sm_100`, vendor GEMM libraries maintain two disjoint kernel pools:
1. **Heuristic-only JIT pool (`algo_id=66`, `nvjet_sm100_*`):** Dynamically specialized kernels selected exclusively by the heuristic query API; they are absent from the explicit algorithm-ID enumeration API and cannot be reconstructed via explicit init + attribute setters.
2. **Enumerable static pool (`algo_id` in `{16, 21, 23, 24}`):** Legacy template kernels whose tile, stage, cluster, and split-K attributes can be configured explicitly.

Measured on `M=144`, FP16 inputs, FP32 accumulate across 2,760 explicit configurations:

| Projection Shape (`M=144`) | Heuristic JIT (`nvjet`) | Best Explicit Bit-Exact | Relative Speed |
|---|---:|---:|---:|
| `1024 -> 3072` | 3.888 us | 6.338 us | 0.613x |
| `1024 -> 1024` | 3.269 us | 6.078 us | 0.538x |
| `1024 -> 4096` | 4.204 us | 9.049 us | 0.465x |
| `4096 -> 1024` | 7.176 us | 16.438 us | 0.437x |

Because even the vendor's own non-JIT kernels trail the JIT incumbent by $1.6\times\text{--}2.3\times$, explicit tile sweeps over legacy IDs (or naive DSL-generated kernels) cannot beat the heuristic on standard dense shapes. The only exact win came from changing the **problem formulation** fed to the heuristic: materializing a `(K, N)` weight layout instead of `(N, K)` shifted the heuristic's JIT selection from `..._TNT` to `..._NNT` (4.7–6.9% faster).

**Reduction re-association and bit-exactness:** Across 2,792 configurations checked for exact equality:
- `split-K > 1`: **0 / 2,070** bit-exact (max abs diff `3.906e-3`, 1 FP16 ULP) because splitting $K$ re-associates floating-point summation.
- `split-K == 1` (heuristic `algo_id=66`): **26 / 26** bit-exact.
- `split-K == 1` (explicit): **640 / 696** bit-exact; **56 / 696 (8.0%)** in `algo_id` 16 and 24 still drifted by `3.906e-3` due to internal $K$-reduction re-association.

## Actionable Rule
1. Do not spend engineering cycles sweeping explicit legacy algorithm IDs on `sm_100` when the heuristic already selects JIT `nvjet` kernels; search only within the heuristic's returned shortlist or transform the problem (operand transpose layout, fused epilogue, or batching shape) so the heuristic selects a faster JIT variant.
2. When sweeping candidate configs, filter with the library's validity-check API and query hardware capability lists (`TILE_IDS`, `STAGES_IDS`, `CLUSTER_SHAPE_IDS`) before timing.
3. Never assume `split-K == 1` guarantees bit-exactness across algorithm families; verify exact equality per shape on real activations whenever autoregressive drift sensitivity demands bit-identity.

## Verification & Falsifier
- Profile active kernel symbols in `nsys` or `ncu`: if `nvjet_sm100_*` is already running, benchmark heuristic shortlist + layout transposes (`TNT` vs `NNT`) rather than explicit non-JIT IDs.
- Validate every candidate configuration with element-wise equality (`max_abs_diff == 0`) if bit-exact rollout parity is required.

## Pitfalls
- Confusing row-major `(M, N)` with column-major `(N, M)` matrix descriptors: row-major `Y(M,N) = X(M,K) W(N,K)^T` maps to column-major `(m=N, n=M, k=K, transA=T, transB=N)`.
- Passing an 8-byte workspace size to an enum slot expecting a 4-byte search-mode attribute triggers invalid-value errors in low-level FFI bindings.
