---
id: gdn-prefill-flashinfer-conventions
op: gdn.prefill
technique: kernel-substitution
bottleneck: compute-bound
hardware: NVIDIA sm_120 (Blackwell 8 GB) and sm_100 (Blackwell)
regime: long-context fresh prefill (B=1, 4K-8K, head_dim=128, cache_len=0) in gated linear-attention (GDN) layers
verdict: WIN
effect: Substituting a fused chunked GDN prefill kernel on sm_120 raises prompt throughput from 7,116.6 to 9,618.9 tok/s at 4K (+35.2%) and 6,573.3 to 9,551.5 tok/s at 8K (+45.3%) once decay parameterization, external Q/K L2 norm, and state transpose conventions are aligned; on sm_100, decode kernels requiring BF16 SSM state fail multi-batch numerical parity.
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder
preconditions: fresh prefill (cache_len == 0, T > 1); head_dim == 128; decay passed as positive alpha = exp(g) and beta = sigmoid(b) in FP32; Q/K pre-normalized externally to match reference precision; final state transposed [N, H, V, K] -> [B, H, K, V]; DSL/kernel compilation warmed outside CUDA graph capture
failure-modes: passing raw log-decay g to a kernel that computes log(alpha) internally produces NaNs; enabling in-kernel Q/K L2 normalization drifts heavily (rel-error ~2.98 at T=512 vs max-abs 0.00391 with external norm); omitting [V,K] -> [K,V] final state transpose corrupts all subsequent decode steps; forcing BF16 recurrent SSM state during decode breaks multi-batch (B=8) discrete parity
---

## Hardware & Mathematical Mechanism
Chunked Gated DeltaNet (GDN) prefill reformulates token-serial state recurrence $S_t = \alpha_t S_{t-1} (I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ into matrix-multiply-rich intra-chunk and inter-chunk stages that saturate Tensor Cores on long sequences (`4K–8K`). Moving from an unfused chunked reference to a fused Tensor Core kernel on `sm_120` lifted prompt throughput by $+35.2\%$ at 4K (`7,116.6 -> 9,618.9 tok/s`) and $+45.3\%$ at 8K (`6,573.3 -> 9,551.5 tok/s`).

Three mathematical ABI invariants separate exact convergence from silent corruption or `NaN`s:
1. **Decay parameterization:** Reference implementations often compute log-decay $g \le 0$. High-throughput prefill kernels frequently expect positive decay $\alpha = \exp(g) \in (0, 1]$ and gating $\beta = \sigma(b)$ in `FP32` and take $\log(\alpha)$ internally. Passing raw negative $g$ directly yields $\log(g) = \text{NaN}$.
2. **Q/K $L_2$ normalization precision:** In-kernel low-precision or approximate reciprocal-sqrt Q/K normalization produced severe numerical drift (`rel-error ~ 2.98` at $T=512$), whereas external `FP32` pre-normalization with in-kernel normalization disabled brought isolation error down to `max_abs = 0.00390625` ($2^{-8}$).
3. **Recurrent state layout:** Chunked kernels often emit final hidden state as `[N, H, V, K]`, whereas decode caches store `[B, H, K, V]`; an explicit transpose is mandatory at the prefill-to-decode boundary.

**Architecture & precision transfer (`sm_100`):** On a large multi-GPU hybrid decoder (`B=1/8/32/108`), decode kernels that mandate `BF16` SSM recurrent state (instead of `FP32`) altered discrete `B=8` outputs even under a matched reference kernel using `BF16` state. Thus the state precision requirement itself—not merely kernel arithmetic—governs whether a decode substitution is numerically admissible.

## Actionable Rule
1. Gate fused chunked GDN prefill strictly to fresh prefill (`cache_len == 0, T > 1`), leaving prefix/chunked continuation and decode on verified state-compatible paths.
2. Pre-normalize $Q$ and $K$ externally, pass $\alpha = \exp(g)$ and $\beta = \sigma(b)$ as `FP32` varlen tensors with in-kernel Q/K norm disabled, and transpose the output state `[N, H, V, K] -> [B, H, K, V]`.
3. Warm up kernel JIT compilation and `cu_seqlens` workspace allocation for target sequence lengths prior to CUDA graph capture.
4. Before adopting any decode GDN kernel that narrows recurrent SSM state from `FP32` to `BF16`, run a pure dtype control across all target batch sizes (`B=1..108`) to verify output invariance.

## Verification & Falsifier
- Compare single-layer GDN prefill outputs and final state against an `FP32`/`FP64` reference at $T \ge 512$; assert finite outputs and `max_abs <= 4e-3`.
- Validate end-to-end teacher-forced token parity (`>= 127/128` vs negative control failing near `111/128`) and measure steady-state prompt throughput at 4K and 8K.

## Pitfalls
- Assuming a `NaN` in a GDN kernel swap is a memory bug when it is actually $\log(g)$ evaluated on a negative log-decay input.
- Benchmarking a `BF16`-state decode kernel before proving that `BF16` recurrent state preserves model accuracy at multi-sequence batch sizes.
