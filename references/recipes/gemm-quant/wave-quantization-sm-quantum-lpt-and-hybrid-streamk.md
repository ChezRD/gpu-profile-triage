# `wave-quantization-sm-quantum-lpt-and-hybrid-streamk`

- **Op:** `gemm.projection`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Live `sm_89` silicon (`34 SMs`, `2 CTAs/SM`, `P=68`) proves that under multi-CTA compute-bound execution, hardware backfills vacated SM slots so the **true wave quantum is `N_SM` (`34`), NOT `P = N_SM × CTAs/SM` (`68`)**: `T = 102` (`1.50×P = 3.00×N_SM`) hits **`97.9%` of peak (`166.98 TOPS`)** while `T = 35/69/103/137` (`k·N_SM + 1`) are the true `-20%..-49%` cliffs; for skewed causal/MoE workloads, **LPT reverse launch order** wins `+10.1%` (`0` regs/sync) and **hi+lo folded pairing** wins `+43.2%` on single-wave grids.

## Mechanism & Math

### 1. The Real Wave-Quantization Quantum (`N_SM` vs `P = N_SM × C`)
Textbooks approximate wave efficiency using full-residency capacity $P = N_{\text{SM}} \cdot C$:
$$\eta_P(T, P) = \frac{T}{P \cdot \lceil T / P \rceil}$$
That formula is **only accurate when `C = 1 CTA/SM` or when every wave drains through a global/grid barrier**. For compute-bound kernels with `C >= 2 CTAs/SM`, as soon as one CTA on an SM retires, the hardware GigaThread scheduler immediately dispatches the next CTA into the vacated slot. Therefore, the real makespan across $T$ uniform tiles is governed by the **per-SM CTA count** $\lceil T / N_{\text{SM}} \rceil$:
$$\eta_{\text{SM}}(T, N_{\text{SM}}) = \frac{T}{N_{\text{SM}} \cdot \lceil T / N_{\text{SM}} \rceil}$$
- **Critical consequence on non-power-of-2 SM counts** (e.g., `34` SMs on RTX 4060 Ti, `128` on RTX 4090, `132` on H100, `170` on RTX 5090):
  - `T = 102 = 3 × 34` (`1.50` full waves at `P=68`) runs `3` CTAs on every single SM (`100%` balanced -> **`97.9%` peak TOPS**, NOT `75%`!).
  - `T = 35, 69, 103, 137` (`k · N_SM + 1`) puts `k + 1` CTAs on SM 0 while `33` SMs finish after `k` CTAs, triggering an immediate **`-20%` to `-49%` throughput cliff** from **1 single tile**!

### 2. Strict 4-Level Wave-Division Decision Hierarchy (Cheapest -> Most Complex)
Always climb this ladder in order — never jump straight to Stream-K spin-locks when Level 1 or Level 2 fixes the tail at zero synchronization cost:

1. **Level 1 — Tile-Shape `(BM, BN)` Aspect Swap + `C >= 2 CTAs/SM` Unlock (`0` sync cost):**
   - Pick `(BM, BN)` (`128×128`, `128×64`, `64×128`, `64×64`) to maximize $\eta_{\text{SM}}(T, N_{\text{SM}}) \times \text{AI}(BM, BN)$ while keeping `SMEM <= 48–49 KiB` (`C >= 2`).
   - Example on `34` SMs: if `128×128` produces `T = 36` (`eta_SM = 52.9%`), switching to `64×128` produces `T = 72` (`eta_SM = 70.6%`) or `64×64` produces `T = 144` (`eta_SM = 84.7%`) with zero reduction overhead.
2. **Level 2 — LPT (Longest-Processing-Time / Reverse Order) & Hi+Lo Folding for Causal / Varlen / MoE (`0` reduction cost):**
   - Under triangular causal masks (`1×..64×` K-steps per query block) or skewed MoE token counts, ascending launch order strands the heaviest blocks alone in the tail wave (`-10%..-43%`).
   - **Multi-wave (`T > 2·P`):** Reverse launch order (`pos = (N_pos - 1) - rank`, sorting longest blocks into Wave 1 and tiny blocks into the tail wave) hides the tail completely (`+10.1%` measured, `0` extra registers or atomics).
   - **Near-1-wave (`T <= 2·P`):** Fold heavy+light pairs (`tile_hi = N-1-r`, `tile_lo = r`) inside each CTA (`grid = T / 2`), making every CTA duration uniform (`+43.2%` measured on `T=128`, exact parity).
3. **Level 3 — Deterministic 2-Stage Split-K (strictly when $T < N_{\text{SM}}$ and $K_{\text{blocks}} \ge 4 \cdot \text{split\_k}$):**
   - When even `64×64` gives $T < N_{\text{SM}}$ (e.g., narrow-N GQA K/V projections at small $M$), slice $K$ across `grid.z = split_k` writing FP32 partials to workspace + deterministic reduction kernel (`0 ATOM/RED`).
   - **Do NOT use Split-K** when $T \ge N_{\text{SM}}$ (unless $T = k \cdot N_{\text{SM}} + 1..4$ with huge $K$) or when $M = 1$ (use warp-GEMV `dp4a`/transposed-IMMA instead; see `m1-decode-mma-streamk-spinlock-vs-dp4a-warp-gemv-anti`).
4. **Level 4 — Hybrid Data-Parallel + Two-Tile Stream-K (when `W_full >= 1`, `0 < T_tail / N_SM < 0.5`, and `K_blocks` is large):**
   - Run full balanced waves as pure Data-Parallel tiles (`0` fixups, full L2 raster locality) and distribute **only** the ragged tail $T_{\text{tail}} \cdot K_{\text{steps}}$ evenly across all $P$ persistent CTAs (`Q = W_tail / P`, fixup strictly on CTAs crossing a tile boundary).
   - Break-even gate: enable Stream-K tail merge only when `tail_waste_cyc = (1 - eta_SM) * T_wave > fixup_write_read_cyc + l2_miss_tax` (typically `K >= 4096` and `eta_SM < 0.80`; see `l2-bounded-raster-group-m-and-streamk-wave-merge-divisor`).

## Actionable Rule
1. Compute $\eta_{\text{SM}}(T, N_{\text{SM}}) = T / (N_{\text{SM}} \cdot \lceil T / N_{\text{SM}} \rceil)$ using the **live device SM count** (`prop.multiProcessorCount`), not a hardcoded SM count or naive `P = N_SM * C` when `C >= 2`.
2. Avoid landing on `T = k · N_SM + 1..4` (`eta_SM < 0.80`); adapt `(BM, BN)` first, apply LPT reverse/paired order on causal/MoE skew second, deterministic Split-K when `T < N_SM` third, and Hybrid DP+Stream-K only when `K` is large enough to amortize partial fixups.
3. Combine non-uniform work balancing with `C >= 2 CTAs/SM` so hardware backfilling smooths intra-wave jitter automatically.
4. **Decouple Stream-K activation (`N_SM`) from persistent grid size (`P = N_SM * C`) and `SK-2w`/`SK-1w` merge (`P / 10`):**
   - Disable Stream-K whenever `T >= P` and `eta_SM >= 0.90` (including exact `N_SM` multiples like `T = 102 = 3*34` or `T = 170 = 5*34`, where DP ties/beats Stream-K with `0` partial buffer).
   - When Stream-K IS enabled on a `C >= 2` kernel, launch **`P = N_SM * C`** persistent CTAs (`68`, NOT `34` — launching only `N_SM = 34` regresses `-11%..-29%` on `T >= 51`!).
   - For 2-stage deterministic `d_part` Stream-K on `sm_89`, use `SK-2w` (`steady = T - tail_P - P`) strictly when `tail_P <= P / 10` (`1..6` tiles), and `SK-1w` (`steady = T - tail_P`) above `10%` (`+14%..+20%` over `SK-2w` at `T = 85, 104, 119`).

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `34 SMs`, `48 KiB` SMEM = `2 CTAs/SM`, `P=68`, `0 B` stack):**
  - `T = 34` (`1.00×SM`, `0.50×P`): `0.015 ms` / **`150.79 TOPS` (`88.5%` peak)** vs naive `eta_P = 50.0%`!
  - `T = 35` (`1.03×SM`): `0.028 ms` / **`83.86 TOPS` (`49.2%`)** — matches `eta_SM = 51.5%`!
  - `T = 68` (`2.00×SM`): `0.028 ms` / **`162.14 TOPS` (`95.1%`)** -> `T = 69`: `0.041 ms` / **`112.31 TOPS` (`65.9%`)** — matches `eta_SM = 67.6%` (NOT `eta_P = 50.7%`)!
  - **`T = 102` (`3.00×SM`, `1.50×P`):** `0.041 ms` / **`166.98 TOPS` (`97.9%` peak!)** — matches `eta_SM = 100.0%` (disproving naive `eta_P = 75.0%`)!
  - `T = 103` (`3.03×SM`): `0.054 ms` / **`127.16 TOPS` (`74.6%`)** — matches `eta_SM = 75.7%`!
  - `T = 136` (`4.00×SM`): `0.054 ms` / **`167.82 TOPS` (`98.4%`)** -> `T = 137`: `0.067 ms` / **`136.38 TOPS` (`80.0%`)** (`eta_SM = 80.6%`).
  - `T = 204` (`6.00×SM`): `0.080 ms` / **`170.48 TOPS` (`100.0%`)**.
- **Live Causal Triangular Skew (`1×..64×` K-steps, exact checksum parity):**
  - `T = 128` (`2` heads × `64` pos): `D2_pair` (`64` folded `hi+lo` CTAs) `0.055 ms` vs `0.078 ms` = **`1.432×` (`+43.2%`)**.
  - `T = 256` (`4` heads × `64` pos): `D2_lpt` (reverse LPT) `0.103 ms` vs `0.114 ms` = **`1.101×` (`+10.1%`)**.
- **Live `SwapAB int8 128x128x64 s2` DP vs 2-stage Stream-K (`sm_89 @ 2535 MHz`, `34 SMs`, `2 CTA/SM`, `P=68`, `128 MiB` cold L2):**
  - `DP` flat on `N_SM=34` steps: `T=35..68` `~0.080 ms`, `T=69..102` `~0.126 ms`, `T=104..136` `~0.150 ms`, `T=138..170` `~0.191 ms`.
  - `T=102` (`3*34`, `eta_SM=100%`) & `T=170` (`5*34`): `DP` `0.1262 / 0.1916 ms` ties/beats `SK-1w`/`SK-2w` (`0.1251 / 0.1929 ms`) with `0` workspace; `T=96` (`eta_SM=94.1%`): `DP` `0.1250 ms` beats `SK-1w` (`0.1271`) and `SK-2w` (`0.1443`, `-13%`).
  - `SK-2w` wins `tail_P <= P/10`: `T=69` `0.0976 vs 0.1465 ms` (`1.29x` vs DP), `T=72` `0.1053 vs 0.1108 ms`, `T=138` `0.1633 vs 0.1965 ms`; `SK-1w` wins above `10%`: `T=75` `0.1100 vs 0.1132 ms`, `T=85 K=4K/8K` `0.1090/0.1904` vs `SK-2w` `0.1275/0.2264 ms` (`+17..19%`), `T=104 K=8K` `0.2307 vs 0.2767 ms` (`+20%`).
  - Launching only `N_SM=34` persistent CTAs (`SK34`) on a `2 CTA/SM` kernel regresses `0.71x..0.89x` across all `T >= 51`; forcing `C=1` (`+32 KiB` dyn SMEM) collapses `P=N_SM=34` and makes every non-multiple of `34` win `+7..45%`.
- **Falsifier:** On memory-bandwidth-bound kernels that need `>= 2 CTAs/SM` simultaneously to saturate DRAM MSHRs (`T = N_SM` only achieves `1 CTA/SM` and drops DRAM% below `70%`), `T = N_SM` will trail `T = 2·N_SM` until enough warps/SM hide memory latency; verify with `ncu` `dram__throughput` vs `smsp__pipe_tensor_cycles_active`.

## Pitfalls
- Applying Stream-K indiscriminately to short-K (`K <= 4096`) or `M = 1` decode GEMMs destroys L2 reuse and adds spin-lock/atomic fixup overhead larger than the wave tail it removes.
- Evaluating `D2_pair` (`T / 2` CTAs) without checking `eta_SM(T / 2, N_SM)`: on `T = 256 -> 128` CTAs (`3.76 × 34` SMs), `128` introduced a small `N_SM` tail (`0.108 ms`) so pure `LPT` (`256` CTAs, `0.103 ms`) won; always check both `T` and `T/2` against `N_SM`.
