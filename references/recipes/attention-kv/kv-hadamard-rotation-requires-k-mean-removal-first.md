# `kv-hadamard-rotation-requires-k-mean-removal-first`

- **Op:** `kv-cache`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Applying Walsh-Hadamard rotation to cached Keys *without* subtracting the per-channel K mean $\mu_K$ first spreads key-projection biases into every quantization block, increasing attention KL by `2.9×–18×` (`0.0493` vs `0.00217`); subtracting $\mu_K$ first cancels identically in softmax at zero read-time cost.

## Mechanism & Math
Models with key-projection bias (e.g. biased-key architectures) or strong persistent channel offsets (strong-channel-offset architectures) concentrate up to `98%–99.9%` of Layer-0 `||K||^2` into a static per-channel mean vector $\mu_K \in \mathbb{R}^d$.
- Under unrotated block-16/32 token-wise quantization, $\mu_K$ only inflates the 1–2 blocks containing the outlier channels.
- Under orthogonal Hadamard rotation $K' = K H^\top$ **without** mean removal, $H$ disperses $\mu_K$ evenly across *all* $d$ coordinates, inflating the block scale $s_b = \max |k'_{b}| / Q_{\max}$ of **every** block and crushing the token-dependent signal!
- Subtracting $\mu_K$ before rotation ($K' = (K - \mu_K) H^\top$) is **mathematically exact in softmax**:
 $$q^\top (k_i - \mu_K) = q^\top k_i - q^\top \mu_K \implies \text{softmax}(q^\top (K - \mu_K)) \equiv \text{softmax}(q^\top K)$$
 because $-q^\top \mu_K$ is constant across all keys $i$, requiring **0 extra ops and 0 bytes** at decode read time (unlike V-mean removal, which requires restoring $+\mu_V$ after $PV$).
- Paired with keeping the first `1..4` attention sink tokens (and Layer 0 on key-biased models where $\mu_K$ varies with RoPE position $p$) in `FP16`/`BF16`, KL drops back to BF16 parity.

## Actionable Rule
**NEVER** enable Hadamard/FWHT rotation on low-bit `K` caches (`FP4`/`INT4`/sub-5-bit) without first subtracting per-(layer, kv_head) calibrated $\mu_K$ (computed excluding sink tokens) at KV-write time, AND keeping the first `4` sink tokens + Layer 0 (on biased-key architectures) in `BF16`/`FP16`.

## Verification & Falsifier
- Empirical probe: rotating $K$ with 2 bias channels ($\mu \in \{+25, -18\}$) raised KL from `0.017133` (naive) to **`0.049325`**, whereas mean-removal + rotation dropped KL **`22.7×`** to **`0.002173`**.
- Matches empirical 7B–8B checkpoint KV sweeps: rotation without mean removal degrades KL `0.029 -> 0.281` (up to `7.05` collapse on biased-key models), whereas mean-removal + rotation recovers `0.0114–0.0167`.

## Pitfalls
- Removing $\mu_K$ *without* retaining BF16 sink tokens degrades models whose token 0 has extreme norm (`+25%` KL on strong-sink 8B models).
- In models with a large pre-RoPE key bias $b_K$ (biased-key models), $\text{RoPE}(b_K, p)$ rotates slowly with position $p$, so a static post-RoPE $\mu_K$ degrades past 8K in Layer 0 unless Layer 0 stays `BF16` or $b_K$ is subtracted pre-RoPE.
