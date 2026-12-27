# `sparse-attn-certified-1xtf32-to-3xtf32-and-paired-gqa-merge`

- **Op:** `attention.prefill`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Certified two-pass `1×TF32 -> 3×TF32` sparse-attention Top-K screening achieves **`0 / 64` Top-K mismatches** while rescoring only **`0.81%`** of blocks — **strictly requiring the two-sided `[tau_lo, tau_hi]` interval bracket** (single-threshold `tau_lo` misses `5–7/64` queries!) AND **TC compute-bound `M >= 64` tiling** (on DRAM-bound scalar dot products it is `0.94×` slower); similarly, **2-token paired GQA streaming merge** wins ONLY on `m16n8k16` TC kernels where `GQA=8` wastes half the 16-row M-tile (on SIMT without TC M-tile waste, serial `tid==0` merge + halved CTA count regresses **`0.36–0.46×`**!).

## Mechanism & Math
1. **Rigorous two-sided `[tau_lo, tau_hi]` certification for `1×TF32 -> 3×TF32` Top-K:**
   - Single-pass `TF32` (`10`-bit mantissa) runs `3×` fewer Tensor Core MMAs than exact `3×TF32` (`Q_0 K_0 + Q_0 K_1 + Q_1 K_0`), with analytical per-block rounding error bounded by $\epsilon_{q,b} \le c \cdot 2^{-10} \|q\|_2 \|k_b\|_2$ (`c = 2.5` conservative margin).
   - **Critical math requirement (two-sided bracket):** Let $\tau_{\text{lo}}$ be the $K$-th largest **lower** bound ($s_{q,b} - \epsilon_{q,b}$) and $\tau_{\text{hi}}$ be the $K$-th largest **upper** bound ($s_{q,b} + \epsilon_{q,b}$). A block $b$ can affect the exact Top-K boundary if and only if its error interval overlaps $[\tau_{\text{lo}}, \tau_{\text{hi}}]$, i.e.:
     $$s_{q,b} + \epsilon_{q,b} \ge \tau_{\text{lo}} \quad \text{AND} \quad s_{q,b} - \epsilon_{q,b} \le \tau_{\text{hi}}.$$
   - Checking only a single threshold `tau_lo` (`s + e >= tau_lo && s - e <= tau_lo`) fails to rescore blocks sitting strictly between `tau_lo` and `tau_hi` (`5–7 / 64` Top-K mismatches!). With the two-sided `[tau_lo, tau_hi]` bracket, **`0 / 64` queries mismatch** while only **`0.81%`** of blocks enter `3×TF32` rescoring!
   - **Compute-bound vs DRAM-bound crossover:** Because Pass 1 still reads 100% of `K`, certified `1×TF32 -> 3×TF32` ONLY speeds up **compute-bound Tensor Core** prefill (`M >= 64` queries sharing `K` tiles in SMEM across `>= 4,096` blocks / `16K+` context). On a DRAM-bandwidth-bound scalar scorer, reading `K` + extra `scores/eps` pass is `0.94×` slower (`1,744 -> 1,862 us`).
2. **Paired 2-token GQA (`GQA=8 -> 16` M-rows) streaming two-pointer merge crossover:**
   - On `m16n8k16` Tensor Core sparse attention, `GQA = 8` leaves `8/16` M-rows idle (`50%` wasted TC throughput). Pairing 2 adjacent query tokens `(q0, q1)` per CTA fills all `16/16` M-rows, launches longest causal pairs first (`gridDim.x - 1 - blockIdx.x`, LPT), and streams a two-pointer merge over sorted sparse KV lists `ids0`, `ids1` to fetch shared KV cells once (`bm0`, `bm1` bitmasks), overlaying K/V in a SMEM `union` (`<= 37 KiB` -> `2 CTAs/SM` on `sm_89`).
   - **Sharp SIMT / low-overlap falsifier:** On SIMT attention (or whenever `tid == 0` runs the serial two-pointer merge while 127 threads stall and halving CTAs reduces SM occupancy), pairing 2 tokens regressed **`2.2–2.8×` (`0.36×` at 60% overlap, `0.46×` at 95% overlap)**! Use paired 2-token merge **exclusively** on `m16n8k16` TC sparse attention with `GQA <= 8` and high adjacent-token KV overlap (`>= 80%`).
   - **Companion 3-pass INT8 TC attention scale-split penalty:** In 3-slice INT8 TC prompt attention (`s8.s8`/`u8.s8` + 6-`PRMT` register 4×4 V-transpose), aligning KV scales to `per-32` instead of warp-slice `per-64` forces `2×` the `P@V` IMMAs and discards half the lanes (`gq=2`), erasing INT8's `2×` `sm_89` TOPS advantage over FP16 `HMMA`!

## Actionable Rule
1. For certified `1×TF32 -> 3×TF32` sparse-attention Top-K screening, **always** compute both `tau_lo` ($K$-th largest lower bound) and `tau_hi` ($K$-th largest upper bound) and rescore all blocks with `s + eps >= tau_lo && s - eps <= tau_hi` (`0` Top-K mismatches); enable **only** on TC-compute-bound prefill (`M >= 64`, `nb >= 4,096`), never on DRAM-bound decode/scalar scoring.
2. Pair 2 adjacent GQA tokens via streaming two-pointer merge **only** on `m16n8k16` Tensor Core sparse prefill when `GQA <= 8` (reclaiming 50% idle TC M-rows) and adjacent-token overlap is high (`>= 80%`); never apply serial `tid == 0` merge to SIMT attention.
3. Align INT8 KV scale groups to the warp's `P@V` dim slice (`64`) so `P@V` never pays a `2×` dual-scale IMMA split penalty.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nq = 64, nb = 16,384, D = 128, topK = 512`):**
  - Certified `1×TF32 -> 3×TF32` exactness:
    - Single-threshold `tau_lo` (`1.5e-3` / `2.5e-3`): **`5/64` to `7/64` Top-K mismatches** (`0.25–0.43%` rescored).
    - Two-sided `[tau_lo, tau_hi]` bracket (`2.5e-3`): **`0 / 64` Top-K mismatches** (`0.81%` rescored!).
    - Scalar DRAM-bound timing (falsifier!): `full_3x = 1,744.28 us` vs `cert_1x + rescore = 1,862.20 us` (`0.94×` — proves TC compute-bound `M >= 64` tiling is mandatory for wall speedup!).
  - Paired 2-token GQA streaming merge on SIMT (`n_tok = 256, GQA = 8, topK = 512, D = 128`, falsifier!):
    - `60%` overlap: `1tok = 329.45 us` vs `2tok_merge = 920.71 us` (**`0.36×`**).
    - `80%` overlap: `1tok = 293.79 us` vs `2tok_merge = 673.45 us` (**`0.44×`**).
    - `95%` overlap: `1tok = 300.24 us` vs `2tok_merge = 651.40 us` (**`0.46×`**).
- **Falsifier:** Both optimizations reverse on DRAM-bound / SIMT workloads; gate `1×TF32 -> 3×TF32` strictly on `M >= 64` TC prefill (`nb >= 4,096`) and gate 2-token GQA merge strictly on `m16n8k16` TC `GQA <= 8` with `>= 80%` overlap.

## Pitfalls
- Omitting `tau_hi` in certified Top-K screening silently produces wrong Top-K sets (`~10%` of queries!) whenever multiple candidates fall inside `[tau_lo, tau_hi]`.
- Keep the 2-token streaming merge loop uniform across the CTA (`__syncthreads()` outside `if (tid == 0)`) and broadcast termination via shared `s_cnt` so non-zero threads never hang on the last partial chunk!
