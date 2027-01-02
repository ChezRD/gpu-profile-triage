# `gdn-wy-binary-block-inversion-log-depth`

- **Op:** `gdn.prefill`
- **Bottleneck:** `coherence-and-sync`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Inverting the chunked GDN WY lower-triangular matrix `(I + L)^-1` via recursive Binary Block Inversion (`[A 0; C D]^-1` cross-block `-D^-1 C A^-1`) cuts CTA barrier depth from `O(C)` (`126–190` barriers) to `O(log C)` (`12–14` barriers) with zero cumulative-decay divisions, speeding `sm_89` inversion `1.39×` at `C = 64` (`0.452 -> 0.324 ms`) and `1.36×` at `C = 96` (`0.844 -> 0.621 ms`) at `1e-6` FP64 residual — while amplifying round-off `~3.8–4.5×` more than sequential substitution on severely ill-conditioned (`cond >> 100`) chunks.

## Mechanism & Math
In chunkwise Gated DeltaNet (GDN / WY representation), forming $T = (I + \operatorname{tril}(\beta_i D_{ij} K_i K_j^T, -1))^{-1}$ inside shared memory (`L[C][C+1]` FP32 with `+1` bank-conflict pad) via standard row-by-row forward substitution requires $C - 1$ sequential steps (`2(C-1)` `__syncthreads()` barriers), leaving most of the 256 threads idle during early rows (`i < 32`).

For a unit lower-triangular block matrix $\begin{bmatrix} A & 0 \\ C & D \end{bmatrix}$, its exact inverse is:
$$\begin{bmatrix} A & 0 \\ C & D \end{bmatrix}^{-1} = \begin{bmatrix} A^{-1} & 0 \\ -D^{-1} C A^{-1} & D^{-1} \end{bmatrix}.$$
Because diagonal blocks of size $M = 1, 2, 4, \dots, C/2$ are already inverted in place from the previous level, each level updates **only** the off-diagonal $M \times M$ cross blocks in two embarrassingly parallel matrix-multiply phases (`C <- C * A^-1`, then `C <- -D^-1 * C`), exposing full 256-thread parallelism across all $\lceil \log_2 C \rceil$ levels. Pairing this with a direct cumulative-product decay table `g[i][j+1] = prod_{r=j+1}^i decay[r]` eliminates `exp(G_i - G_j)` cumulative-decay divisions that underflow/overflow FP32.

## Actionable Rule
1. For well-conditioned chunked GDN/WY triangular solves (`C in {32, 64, 96}`, `L[C][C+1]` FP32 SMEM with `OZAKI_FP32_BOUNDARY(reason=tri_solve, ...)`), replace $O(C)$ row-by-row forward substitution with compile-time unrolled Binary Block Inversion `invert<1..C/2>` (`2 * ceil(log2(C))` barriers).
2. Build `g[i][j+1]` by backward cumulative multiplication inside a 32-thread warp rather than dividing cumulative exponentials (`exp(G_i) / exp(G_j)`).
3. Monitor `REG` and chunk condition number: at `C = 96`, `invert<1..64>` rises from `40 -> 63` regs (`STACK = 0 B`).

## Verification & Falsifier
- **Silicon probe (`sm_89 @ 2535 MHz`, 256 threads/CTA, `L[C][C+1]` FP32 SMEM, FP64 residual `||(I+L) * inv - I||_inf`):**
  - `C = 64, B = 2048` (normal `str=0.35`): sequential `0.452 ms` (`res = 1.39e-6`) -> binary **`0.324 ms`** (`res = 2.39e-6`, **`1.39×` speedup**, `44` regs, `0 B` stack).
  - `C = 96, B = 1024` (normal `str=0.35`): sequential `0.844 ms` (`res = 1.43e-6`) -> binary **`0.621 ms`** (`res = 4.33e-6`, **`1.36×` speedup**, `63` regs, `0 B` stack).
  - Stiff/ill-conditioned stress test (`str=0.95`, `cond >> 100`): binary amplifies round-off `3.8×–4.5×` more than sequential (`C=64`: `151` vs `39`; `C=96`: `4.02e8` vs `9.01e7`) because intermediate block products `-D^-1 C A^-1` square condition factors.
- **Falsifier:** For tiny chunks (`C <= 16`) where warp-level register forward substitution needs `0` CTA barriers, or on high-condition-number chunks (`cond >= 100`) without gate factoring, keep sequential FP32 forward substitution (or split chunks to `C <= 32`) to preserve stability.

## Pitfalls
- Omitting the `+1` column pad (`L[C][C]` instead of `L[C][C+1]`) causes 32-way SMEM bank conflicts on vertical reads `L[p][col]` during both multiply phases.
- Reusing `L[row][col]` in-place without staging outputs in thread registers `v[count]` across a `__syncthreads()` creates a RAW/WAR SMEM data race (`faial-drf` / `racecheck`).
