# `gdn-wy-m16-smem-cliff-and-split-dv-waves`

- **Op:** `gdn.prefill`
- **Bottleneck:** `occupancy`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Decoupling state-independent WY preparation from the recurrent scan and splitting `Dv` into `32`-column `4`-warp tiles (`192` CTAs) avoids the `M=24` `>50 KB` SMEM 1-CTA/SM cliff and lifts 34-SM `sm_89` wave efficiency from `70.6%` (at `96` CTAs) to `94.1%` while cutting scan barriers from `4` to `2` per chunk.

## Mechanism & Math
On `sm_89` (`34 SMs`, `100 KB` SMEM/SM, `48` warps/SM), fused GDN WY+scan kernels hit two coupled hardware cliffs:
1. **SMEM capacity cliff (`M=16` vs `M=24`):** Crossing `50,176 B` SMEM (counting `+1,024 B` reserved SMEM/CTA on `sm_89+`) halves SM residency from `2 CTAs/SM` (`68 CTAs/wave`) to `1 CTA/SM` (`34 CTAs/wave`). For a 48-head grid (`96` CTAs at `split_dv=2`), waves jump `1.41 -> 2.82` (`3` full waves) and warp occupancy collapses to `16.7%` (`8.3%` at `128` threads).
2. **`split_dv` wave-tail & latency-hiding cliff:** Even at `2 CTAs/SM`, `48` heads (`split_dv=1`, `0.71` waves) leaves `29.4%` of SMs idle, and `96` CTAs (`split_dv=2`, `8` warps/CTA) runs `1.41` waves (`70.6%` wave efficiency). Splitting `Dv=128` into **`split_dv=4`** (`32` columns/CTA, `4` warps = `128` threads -> **`192` CTAs**) and hoisting state-independent `K K^T`, `Q K^T`, and WY `(I + L)^-1` into a separate chunk-parallel preparation kernel (`chunk * H` grid) removes `sAT`, `sa`, and `2` barriers/chunk from the recurrent scan kernel, shrinking scan SMEM to `<= 32 KB` (`3 CTAs/SM` = `102 CTAs/wave`, `1.88` waves = **`94.1%` wave efficiency**). Similarly, for latency-bound per-token GDN decode (`S=128, H_v=48`), packing multiple heads per CTA (`MAX_H=8`, `24` CTAs = `4.4%` wave fill) starves SMs behind 600-cycle DRAM latency; setting `MAX_H=1` (`192` CTAs) restores latency hiding across all SMs.

## Actionable Rule
1. Never raise WY tile size `M` past the `2 CTA/SM` SMEM ceiling (`~48 KB` usable on `100 KB` `sm_89`, accounting for `+1,024 B` reserved SMEM/CTA); fall back to `M=16` (`<= 48 KB`) if `M=24` forces `1 CTA/SM`.
2. When `H_v` (`<= 48`) leaves `grid < 2 * sm_count` or poor wave efficiency (`< 80%`), split `Dv` across CTAs (`split_dv=4`, `32` value columns, `4` warps/CTA -> `192` CTAs) and split state-independent WY preparation (`K K^T`, `Q K^T`, `(I+L)^-1`) into an embarrassingly parallel `(chunks * H_k)` kernel so the sequential chunk-scan stays `<= 32 KB` SMEM (`3 CTAs/SM`) with `2` barriers/chunk.
3. For latency-bound per-token GDN steps, set heads-per-CTA `MAX_H = 1` (plus `split_dv` if needed) until active warps cover memory latency across all SMs.

## Verification & Falsifier
- Empirical probe: `WY16 -> WY24` drops `2 -> 1 CTA/SM` (`33.3% -> 16.7%` occ at 256th; `16.7% -> 8.3%` at 128th); `split_dv=4` (`32 KB`, `128th`, `192` CTAs) achieves `3 CTA/SM`, `1.88` waves (`94.1%` tail efficiency vs `70.6%` at `96` CTAs).
- Verify via `ncu` (`launch__waves_per_multiprocessor`, `sm__warps_active.avg.pct_of_peak_sustained_active`, `smsp__stall_barrier.pct`).
- **Falsifier:** If `split_dv=4` keeps `SMEM > 50 KB` (e.g., `63 KB` double-buffered BF16 scan), `3 CTA/SM` collapses to `1 CTA/SM` (`5.65` waves, `8.3%` occ) — only split to `192` CTAs when scan SMEM fits `<= 32 KB` (`3 CTAs/SM`) or `<= 49 KB` (`2 CTAs/SM`).

## Pitfalls
- Splitting `Dv` across CTAs without moving state-independent `K K^T`/`Q K^T`/WY solve out of the scan loop duplicates `split_dv`-times redundant triangular solves and bloats SMEM past `50 KB`.
- Forgetting `+1,024 B` reserved SMEM/CTA on `sm_89+` causes `49,152 B` static+dynamic SMEM allocations to spill from `2 CTAs/SM` (`100,352 B` <= `102,400 B`) to `1 CTA/SM` if even `1 KB` extra static SMEM is added.
