# `smsp-occupancy-staircase-1cta-vs-2cta-barrier-staggering`

- **Op:** `cuda.kernel`
- **Bottleneck:** `occupancy`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** At identical `8 warps/SM` (`2 warps/SMSP`, `16.7%` theoretical occupancy) on `sm_89 @ 2535 MHz`, splitting `1 CTA/SM × 256t (56 KiB)` into `2 CTAs/SM × 128t (48 KiB)` boosts `IMMA.16832 + cp.async + MUFU` throughput **`+27.8%`** (`98.82 -> 126.30 TOPS`, NCU `TC`: `47.2% -> 67.3%`, `mio_throttle`: `2.5% -> 1.0%`) and even beats `2 CTAs/SM × 256t (16w/SM)` (`123.57 TOPS`) because two independent 4-warp barriers let one CTA run Tensor Cores while the sibling CTA waits on `cp.async`, `__syncthreads()`, or epilogue.

## Mechanism & Math

### 1. Exact SMSP Register & SMEM Occupancy Staircase (`sm_80..sm_120a`)
Each SM has `4` sub-partitions (SMSPs), `16,384` 32-bit registers per SMSP (`65,536` / SM), and allocates registers in **8-register per-thread (`256`-register per-warp)** steps:
$$R_{\text{alloc}} = 8 \cdot \left\lceil \frac{R_{\text{used}}}{8} \right\rceil, \qquad W_{\text{smsp}} = \min\!\left(W_{\max}/4,\; \left\lfloor \frac{16384}{32 \cdot R_{\text{alloc}}} \right\rfloor\right), \qquad \text{CTAs/SM} = \min\!\left(\text{CTA}_{\max},\; \left\lfloor \frac{4 \cdot W_{\text{smsp}}}{W_{\text{cta}}} \right\rfloor,\; \left\lfloor \frac{\text{SMEM}_{\text{SM}}}{\text{SMEM}_{\text{cta}} + \text{SMEM}_{\text{rsv}}} \right\rfloor\right)$$

- Always include hardware reserved SMEM per CTA (`+1,024 B` on `sm_80`/`sm_86`/`sm_89`/`sm_90a`/`sm_100a`/`sm_103a`/`sm_120a` per `cuda_occupancy.h`). Crossing `50,176 B` on a `100 KiB` SM (`sm_86`/`sm_89`/`sm_120a`) drops `2 -> 1 CTA/SM` immediately.
- **Per-arch ceilings (`max_warps / max_ctas / max_smem`):** `sm_80`: `64w / 32 / 164 KiB`; `sm_86`: `48w / 16 / 100 KiB`; `sm_89`: `48w / 24 / 100 KiB`; `sm_90a`/`sm_100a`/`sm_103a`: `64w / 32 / 228 KiB`; `sm_120a`: `48w / 24 / 100 KiB` (`102,400 B`, opt-in `101,376 B`).

| Register Tier (`R_alloc`) | `warps/SMSP` (`sm_86`/`sm_89`/`sm_120a`) | Max `CTAs/SM` @ `128t` (`4w`) | Max `CTAs/SM` @ `256t` (`8w`) | Dead-Zone / Sweet-Spot Note |
|---:|---:|---:|---:|---|
| `<= 32` | `12` (`100%`) | `12` | `6` | Memory-bound streaming GEMV / elementwise |
| `<= 48` | `10` (`83%`) | `10` | `5` | `33..40` and `41..48` lose 2 warps/SMSP per 8-reg cliff |
| `<= 64` | `8` (`67%`) | `8` | `4` | Primary decode / `dp4a` sweet spot |
| `<= 80` | `6` (`50%`) | `6` | `3` | High-occupancy 3-CTA `256t` MMA sweet spot |
| `88..120` | `4..5` (`33..42%`) | `4..5` | **`2` (dead zone!)** | **`88..120 @ 256t` drops `3 -> 2 CTA/SM` without using the `128`-reg budget!** |
| `<= 128` | `4` (`33%`) | `4` | `2` | **Compact 2-CTA/SM MMA sweet spot** (`<= 48–49 KiB` SMEM) |
| `<= 168` | `3` (`25%`) | `3` | `1` | `129..168 @ 256t` collapses to `1 CTA/SM` (`2 w/SMSP`); prefer `128t` (`3 CTA/SM`) or spend up to `240–255` regs! |
| `<= 255` | `2` (`17%`) | `2` | `1` | Wide high-ILP prefill tile (`>= 8` accumulators/warp); combine with named-barrier ping-pong if `1 CTA/SM` |

### 2. Volkov's Law (`ILP × TLP`) & the `1 CTA × 256t` vs `2 CTA × 128t` Barrier-Staggering Paradox
- **Never drop to `1 warp/SMSP` (`4 warps/SM`):** At `1 w/SMSP`, a single scoreboard or barrier stall leaves the SMSP completely idle (`72.22 TOPS` vs `98.82 TOPS` at `2 w/SMSP` = `-26.9%`).
- **2 independent CTAs beat 1 wide CTA at identical warp occupancy:** When `1 CTA/SM × 256t` (`8w/SM = 2 w/SMSP`) hits `__syncthreads()`, `cp.async.wait_group`, or an epilogue, **all 8 warps on the SM stall together**. Splitting into **`2 CTAs/SM × 128t`** (exact same `8w/SM = 2 w/SMSP`, `<= 48 KiB` SMEM) decouples their barriers: CTA-0 continues issuing `IMMA`/`HMMA` while CTA-1 waits on memory or epilogue.
- **Wider barriers hurt even when warps double:** On barrier-heavy loops (`tile_k = 16`), `2 CTAs/SM × 256t` (`16w/SM`) actually ran **`-2.2%` slower** than `2 CTAs/SM × 128t` (`8w/SM`) because synchronizing 8 warps per barrier increases arrival skew more than the extra 2 warps/SMSP hide.

## Actionable Rule
1. **Target `>= 2 CTAs/SM` before chasing `> 4 warps/SMSP`:** Whenever SMEM sits just above `50 KiB` (e.g., `56–64 KiB` on `100 KiB` `sm_86`/`sm_89`), trim 1 pipeline stage or narrow the tile (`128×128 -> 64×128` at `128t`) to fit `<= 48–49 KiB` and unlock `2 CTAs/SM` (`+20%..+28%` TC gain with zero extra warps).
2. **Avoid register dead zones (`88..120` and `136..168` at `256t`):** Either cap down to `80` (`3 CTA/SM`) / `128` (`2 CTA/SM`) with `0 B` spills, or intentionally spend the full `240`-reg `1-CTA` budget for `2×` wider register ILP (never pay the occupancy drop without claiming the registers).
3. **Prefer `2–4 × 128t` CTAs over `1–2 × 256t` CTAs** when K-loops have frequent `__syncthreads()` or epilogue phases and global/SMEM data reuse per CTA remains sufficient (`>= 64×64` tile).
4. **Never drop below `2 warps/SMSP` (`8 warps/SM`)** on Tensor Core or memory-pipelined kernels.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `0 B` stack, `0` spills, identical total `IMMA + cp.async + MUFU.TANH` work, cold `128 MiB` stream, exact checksum parity):**
  - `1 CTA × 128t` (`1 w/SMSP`, `56 KiB`): `0.506 ms` / **`72.22 TOPS`**
  - `1 CTA × 256t` (`2 w/SMSP`, `56 KiB`): `0.369 ms` / **`98.82 TOPS`**, NCU `TC=47.2%`, `occ=14.7/16.7%`, `barrier=14.0%`, `short_sb=13.1%`, `mio=2.5%`
  - **`2 CTA × 128t` (`2 w/SMSP`, `48 KiB`):** `0.289 ms` / **`126.30 TOPS` (+27.8%)**, NCU **`TC=67.3%` (+20.1pp)**, `occ=16.4/16.7%`, `barrier=13.3%`, `short_sb=9.9%`, `mio=1.0%`
  - `2 CTA × 256t` (`4 w/SMSP`, `48 KiB`): `0.295 ms` / **`123.57 TOPS`** (`-2.2%` vs `2×128t`!)
  - `3 CTA × 128t` (`3 w/SMSP`, `32 KiB`): `0.268 ms` / **`136.04 TOPS` (+37.7%)**
  - `5 CTA × 128t` (`5 w/SMSP`, `16 KiB`): `0.255 ms` / **`143.29 TOPS` (+45.0%)**
- **Falsifier:** On large-tile bandwidth-bound GEMMs where shrinking `128×128 -> 64×128` cuts arithmetic intensity `A+B` reuse in half and causes DRAM traffic to exceed L2 capacity (`DRAM% > 80%` while `TC% < 40%`), keep the wider `1 CTA/SM` tile and use intra-CTA named-barrier ping-pong (`warp-specialization-pingpong-ada-named-bar-vs-hopper-setmaxnreg`) instead.

## Pitfalls
- Forgetting `+1,024 B` reserved SMEM/CTA on `sm_89+`: allocating `50,176 B` dynamic SMEM pushes total SMEM to `51,200 B` (`> 51,200 B` half of `100 KiB`) and silently collapses `2 -> 1 CTA/SM`.
- Using 2-argument `__launch_bounds__(256, 2)` when sweeping `-maxrregcount=128` or testing `1-CTA` variants overrides the cap or forces unexpected spills.
