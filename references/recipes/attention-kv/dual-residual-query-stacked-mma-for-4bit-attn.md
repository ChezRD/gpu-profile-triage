# `dual-residual-query-stacked-mma-for-4bit-attn`

- **Op:** `attention.decode`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Decomposing a 4-bit quantized query into $q^{(1)} + Q(q - q^{(1)})$ and stacking $q^{(2)}$ into the unused `N`-padding rows of a transposed `K @ Q^T` MMA cuts query logit MSE share from `~50%–60%` down to `<1%` inside **one** Tensor Core MMA per KV tile.

## Mechanism & Math
In native 4-bit attention (`Q` and `K` both in `FP4`), logit error decomposes as $\tilde{q}^\top \tilde{k}_i - q^\top k_i = \tilde{q}^\top \delta k_i + \delta q^\top k_i$. Because $\delta q$ is broadcast across all $N_{\text{ctx}}$ keys, single-pass 4-bit `Q` accounts for `50%–60%` of total logit MSE!
Representing $q \approx q^{(1)} + q^{(2)}$ where $q^{(1)} = Q(q)$ and $q^{(2)} = Q(q - q^{(1)})$ have completely different block-scale magnitudes prevents merging them before MMA, but in transposed GQA decode ($S^\top = K Q^\top$ with $G \le 4$ query heads vs minimum MMA column width $N_{\min} = 8$ or $16$), rows $G \dots 2G-1$ of `Q` are **unused zero padding**. Placing $q^{(2)}$ in rows $G \dots 2G-1$ computes both $K q^{(1)\top}$ and $K q^{(2)\top}$ in **1 MMA**, and softmax threads sum columns `h` and `G + h` in FP32 registers before `max`/`exp2`.

## Actionable Rule
Whenever quantizing `Q` to 4-bit for GQA decode with $2G \le N_{\min,\text{MMA}}$, pack $q^{(1)}$ and residual $q^{(2)} = Q(q - q^{(1)})$ into adjacent `N`-rows of the transposed query tile (`1` MMA, `0` extra KV reads) and fold `S[h] += S[G + h]` in FP32 registers before online softmax.

## Verification & Falsifier
- Empirical probe: single NVFP4 `Q` had logit MSE `2.30164` vs key-only `1.15204` (`49.9%` query share); Dual-Residual `Q` dropped logit MSE to **`1.16028`** (**`0.7%` query share**).
- Confirmed on 4B–30B dense and MoE models (`60% -> 1%` query error share, `<0.5` pts vs BF16 KV).

## Pitfalls
- Only free when $2G \le N_{\min,\text{MMA}}$; for $G = N_{\min}$ (e.g. $G=8$ on $N=8$), stacking doubles `N`-dimension MMA work (though `QK^T` at decode is still memory-bound, not compute-bound, on `B <= 16`).
