---
id: xe1-dflash-dspine-single-cycle-xmx-swapab-slm-verify-and-moe-union
op: decode.speculative-draft
technique: xe1-dflash-dspine-single-cycle-xmx-activation-swapab-slm-verify-and-moe-union
bottleneck: compute-bound
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX, 448 GB/s GDDR6, OpenCL 3.0 / Level Zero NEO 26.44)
regime: activating full XMX (`dpasw.s8` / `dpas.s4`) during `M > 1` DFlash/DSpine decode + verify + parallel draft in a single zero-skip `CLOSED_REPLAY_CL` cycle without host round-trips
verdict: WIN
effect: On `acm-g10 @ 2400 MHz` (`0` spills, `0 B` priv, `intel_sub_group_block_read8`), `SwapAB dpasw.s8` runs **`M=1..8` flat at `0.078 ms`** (`0.90x` faster than `M=1 dp4a` `0.089 ms`, `2.29x` faster than `M=8 dp4a`), `dpas.s4` runs **`M=1..8` flat at `0.046 ms`** (`5.74 us/tok`) and **`M=16` at `0.060 ms`** (`3.77 us/tok`), `0-priv` SLM-shared `K` multi-token `GQA G=8` verify (`KV=32K`) cuts per-token KV cost **`4.64x` at `M=8` (`21.0 TOPS`)** and **`7.44x` at `M=16` (`33.7 TOPS`)**, and a single-cycle `CLOSED_REPLAY_CL` (`Target Verify(M)` + on-GPU zero-skip accept/commit + multi-WG fused DSpine bridge `4.80 us` + parallel draft `M`) lifts effective decode throughput **`2.58x` (`M=8, tau=4.8`) to `3.24x` (`M=16, tau=6.5`)** over `M=1 dp4a` (**`2.22x` over naive `Verify + D2H + 7x M=1 AR Draft`**); on sparse MoE (`top-8/256`), expert union (`8 -> 102` experts at `M=16`, `6.46x` cost) requires bounded `B=4..8` or cache-aware pruning.
model-scope: any dense or MoE LLM using DFlash block-diffusion or DSpine adjacent-causal-injection speculative drafting on Intel Xe1
preconditions: target model uses quantized `W8A8` (`dpasw.s8`) or `W4A4` (`dpas.s4`) projections and `GQA` KV cache with a parallel `M=8` or `M=16` block drafter
failure-modes: running sequential `K x M=1` autoregressive draft steps + host D2H accept collapses speedup to `1.16x` (leaves XMX idle at `0%`); packing `M=8` verify accumulators into a single subgroup causes `priv=4096B` scratch spills (`3.95x` slowdown: `0.403` vs `0.102 ms`); fusing the DSpine shift bridge into `1` sequential-`M` work-group causes `r[a0.*]` indirect GRF + `UGM_D8_D16` byte-store slowdowns (`1.37x` slower than unfused); scaling sparse offloaded MoE to `M=16..32` without expert-union pruning blows up PCIe traffic `12.7-20.5x`
---

## Hardware & Mathematical Mechanism

Direct GPU-timestamp measurements on `Intel Arc A750 (acm-g10, locked 2400 MHz, OpenCL 3.0 NEO / IGC 26.44, 0 spills, 0 B priv, 0 IND_GRF, 0 UGM_D8_D16, 0 dmesg errors)` establish the exact `M > 1` XMX activation physics for single-cycle DFlash/DSpine speculative decode:

### 1. Free-XMX `M`-Knee (`N=4096, K=4096`, `W8=16 MiB` / `W4=8 MiB`, `intel_sub_group_block_read8`)

| Batch `M` | `W8 dp4a` | `W8 SwapAB` | `W8 dpasw` (`t/t1`) | `W8 TOPS` | `W4 dpas.s4` (`t/t1`) | `W4 TOPS` | `W4 us/tok` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.089 ms` | **`0.078 ms`** | `0.087 ms` (`0.90x`) | `0.39` | **`0.046 ms` (`1.00x`)** | `0.73` | `45.74 us` |
| `4` | `0.135 ms` | **`0.078 ms`** | `0.087 ms` (`0.90x`) | `1.55` | **`0.046 ms` (`1.00x`)** | `2.92` | `11.48 us` |
| **`8`** | `0.179 ms` | **`0.078 ms`** | `0.087 ms` (`0.90x`) | `3.08` | **`0.046 ms` (`1.00x`)** | `5.84` | **`5.74 us`** |
| **`16`** | `0.248 ms` | — | **`0.096 ms` (`1.11x`)** | `5.59` | **`0.060 ms` (`1.32x`)** | `8.90` | **`3.77 us`** |
| `32` | — | — | `0.123 ms` (`1.42x`) | `8.75` | `0.084 ms` (`1.84x`) | `12.73` | `2.64 us` |
| `64` | — | — | `0.174 ms` (`2.01x`) | `12.33` | `0.113 ms` (`2.47x`) | `19.04` | `1.76 us` |

### 2. Zero-Priv Multi-Token `GQA G=8` Verify Attention (`KV=32K, H_kv=4, D=128, K8=16 MiB`)

- **ANTI (Single-SG `M=8` accumulator array -> `priv=4096B`):** `0.403 ms` (`50.32 us/tok`, `5.33 TOPS`, `41.7 GB/s`).
- **WIN (SLM-Shared `K` `4 KiB` + `1 SG per Verify Token` + `block_read8`, `0 B` priv):**
  - `M=1` (`8` Q/KV load): `0.059 ms` (`59.27 us/tok`, `283.1 GB/s`, `4.53 TOPS`, `1.00x/tok`).
  - **`M=8` (`64` Q/KV load, `8` SGs x `1` tok):** **`0.102 ms`** (**`12.78 us/tok`**, **`21.00 TOPS`**, **`4.64x/tok`**, `3.95x` faster than `priv=4096B`!).
  - **`M=16` (`128` Q/KV load, `8` SGs x `2` tok, `0 B` priv):** **`0.128 ms`** (**`7.97 us/tok`**, **`33.68 TOPS`**, **`7.44x/tok`**, total cycle only `2.15x` of `M=1`!).

### 3. Single-Cycle Zero-Skip Loop (`12L` Target + `4L` Drafter, `D=2048`, `CLOSED_REPLAY_CL`, `0` D2H)

| Execution Architecture (`48 MiB` Target + `16 MiB` Drafter, `max_int8_diff=0`) | Cycle Time | Effective `tok/s` | Speedup vs `AR M=1` |
|---|---:|---:|---:|
| Mode 1: `AR Decode M=1` (`dp4a`, `0%` XMX, `tau=1.0`) | `0.332 ms` | `3,016 tok/s` | `1.00x` |
| Mode 2: Naive Speculative (`Verify M=8` + Host D2H + `7x M=1 AR Draft`, `tau=4.8`) | `1.371 ms` | `3,502 tok/s` | `1.16x` (**ANTI**) |
| Mode 3: Single-Cycle DSpine `M=8` (Unfused 2-launch bridge `6.57 us/L`, `0` D2H) | `0.625 ms` | `7,676 tok/s` | `2.54x` |
| **Mode 4a: Single-Cycle DSpine `M=8` (Fused Multi-WG bridge `4.80 us/L`, `0` D2H)** | **`0.617 ms`** | **`7,774 tok/s`** | **`2.58x` (`2.22x` vs Naive)** |
| **Mode 4b: Single-Cycle DFlash/DSpine `M=16` (Fused Multi-WG, `0` D2H, `tau=6.5`)** | **`0.666 ms`** | **`9,766 tok/s`** | **`3.24x` (`+7.9%` vs `M=8`)** |

### 4. Sparse MoE Expert-Union Boundary (`256` Experts, `top-8`, `1 MiB/exp`)

- Unlike dense projections (`t(8)/t(1) = 0.90x`, `t(16)/t(1) = 1.11x`), uniform `top-8/256` MoE expands unique active experts from **`8` (`M=1`, `0.076 ms`) -> `30` (`M=4`, `2.09x`) -> `57` (`M=8`, `3.73x`, `5.34 ms` PCIe floor) -> `102` (`M=16`, `6.46x`, `9.55 ms` PCIe floor) -> `164` (`M=32`, `10.17x`, `15.35 ms` PCIe floor)**.

1. **Zero-Skip Single-Cycle Invariant (Never Run `M=1`):** Slot `0` of `Target Verify(M)` always holds the committed current decode token `t`, guaranteeing `n_accept >= 1` on every cycle (zero wasted decode steps even on full draft rejection). Slots `1..M-1` ride inside the same `dpas.8x8` (`rcount=8`) for `0%` extra latency on `M=8` (`0.078 ms` W8 / `0.046 ms` W4) and only `+11%` (`W8`) / `+32%` (`W4`) on `M=16`.
2. **Eliminating the `M=1` Drafter & D2H Bubble:** Recording `Target Verify(M)` -> `k_gpu_accept_commit_seed` (in-place `kv_len += n_accept`, seeds `[bonus_tok, (T1_mtp), MASK, ...]`) -> `4-5`-layer parallel DFlash/DSpine drafter (`M=8` or `16`) inside **one `CLOSED_REPLAY_CL`** keeps both Target and Drafter on XMX with zero host syncs.
3. **Why Multi-WG Fused DSpine Bridge Beats Both Unfused and `1-WG` Sequential Fusion:** Dispatching `M` parallel work-groups (1 WG per block position `r`, reading `x[r]` and `x[r-1]` from L1/L3 with `float4` loads, `native_recip`, and packed `as_int(convert_char4_sat_rte(...))` stores) eliminates `IND_GRF` (`r[a0.*]`) and `UGM_D8_D16` byte-stores while cutting per-layer bridge latency **`1.37x`** (`6.57 -> 4.80 us`, `max_int8_diff=0`).

## Actionable Rule

1. Replace `M=1` `dp4a` decode + `K x M=1` AR drafters with a single-cycle `CLOSED_REPLAY_CL` running `Target Verify(M=8|16)` (`SwapAB dpasw` for `M <= 8`, `MT=2 dpasw`/`dpas.s4` for `M=16`) + on-GPU zero-skip accept/commit + parallel `M=8|16` DFlash/DSpine drafting (`0` D2H round-trips per round).
2. For `M=8|16` multi-token GQA verify attention, stage `K` once into SLM (`4 KiB`, `intel_sub_group_block_read8`) and assign `1 SG` per verify token (`MT_PER_SG=1` for `M=8`, `2` for `M=16`) so private memory stays strictly `0 B`.
3. Fuse the DSpine adjacent causal injection (`h[r] += sigmoid(g) * h[r-1]`) with `RMSNorm + Q8` using `M` parallel work-groups (`0` `IND_GRF`, `0` `UGM_D8_D16`, `0` `IEEE_DIV`).
4. On offloaded sparse MoE models, cap verify/draft block size at `B=4..8` (or apply cache-aware expert pruning) while keeping dense/shared/QKV/LM-head layers at full `M=8..16` XMX width.

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <kernel_bin>` and assert `spills=0`, `priv=0`, `ind_grf=0`, `ugm_d8_16=0`, `xmx_scl_slm=0`, and `dpas(XMX) > 0` across all verify and draft GEMM/attention kernels.
- Verify `on_gpu_accept` (`n_accept`, `kv_len`, `next_draft[0]`) and fused DSpine bridge (`max_int8_diff <= 1`) against CPU reference.
- **Falsifier:** If sparse MoE expert-union bandwidth at `M=16` exceeds `tau(16)/tau(8)` (`~1.35x`), drop `B` to `8` or prune cold PCIe experts before running `Verify(M)`.

## Pitfalls

- Accumulating `M=8` verify tokens inside a single subgroup overflows `128 GRF` into `4096 B` private memory (`3.95x` slower even with `0` register spills reported in text).
- Fusing the DSpine `0 -> 1 -> ... -> M-1` loop into a single work-group starves `27/28` Xe-cores and triggers `r[a0.*]` indirect GRF indexing (`1.37x` slower than unfused!).

## Related Recipes

- [dspine-adjacent-causal-injection-block-drafting](../speculative-decode/dspine-adjacent-causal-injection-block-drafting.md)
- [speculative-block-diffusion-kv-conditioning](../speculative-decode/speculative-block-diffusion-kv-conditioning.md)
- [xe1-gqa8-head-in-m-dpasw-k5-bfe-k4-s4-and-dual-residual-q](xe1-gqa8-head-in-m-dpasw-k5-bfe-k4-s4-and-dual-residual-q.md)
