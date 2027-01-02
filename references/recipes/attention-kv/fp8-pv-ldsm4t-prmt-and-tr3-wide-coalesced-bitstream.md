# `fp8-pv-ldsm4t-prmt-and-tr3-wide-coalesced-bitstream`

- **Op:** `attention.prefill`
- **Bottleneck:** `smem-bank-conflict`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Transpose-free FP8 `P@V` (`ldmatrix.m8n8.x4.trans.b16` + `__byte_perm(0x6420 / 0x7531)`) runs **`1.32×` faster** (`0.165 -> 0.125 ms`) and cuts SMEM **`2×`** (`4096 -> 2048 B`) on `sm_89`; in-place coalesced `u64 + __shfl_sync` reordering for 3-bit sliding-window bitstreams cuts global LD requests **`5.33×`** and sectors **`2.00×`** (`ncu`-proven), while speculative `ex2_pinned` shows only a small synthetic delta (`+2.7%` hot, `-4.0%` adversarial).

## Mechanism & Math
1. **Transpose-free FP8 `P@V` via `ldsm4t + PRMT(0x6420 / 0x7531)`:**
   - `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` expects `K`-contiguous bytes per column in `B`. Staging an explicit `sVt` buffer consumes extra SMEM, `8× __byte_perm`, and a transpose `__syncthreads()`.
   - Instead, load the untransposed `sV` tile directly via `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (transposing 16-bit pairs), then separate even and odd output columns with 4 `PRMT`s:
     - Even cols: `b0 = __byte_perm(r[0], r[1], 0x6420u)`, `b1 = __byte_perm(r[2], r[3], 0x6420u)`
     - Odd cols:  `b0 = __byte_perm(r[0], r[1], 0x7531u)`, `b1 = __byte_perm(r[2], r[3], 0x7531u)`
   - Both `acc_e` and `acc_o` (`d, d+1`) land in the same thread for shuffle-free `half2` packing in the epilogue.
2. **In-place coalesced reorder for tail-biting 3-bit sliding-window bitstreams (`tr3_wide`):**
   - Adjacent lanes in a 3-bit trellis sliding-window stream overlap by `13` bits (`16 - 3`). Natural `[k-step][tile][96 B]` storage forces 8 strided `u32` loads crossing cache-line boundaries.
   - Reordering each 8-tile group in-place (`0` extra bytes) to `[3 loads][8 tiles][32 lanes][8 B]` lets the warp issue 3 contiguous `uint64_t` loads (`256 B/inst`) and reconstruct the `13`-bit tail-biting overlap via one `__shfl_sync(0xFFFFFFFFu, c0, (lane + 31) & 31)`.
3. **Speculative `asm volatile("ex2.approx.ftz.f32")` (`ex2_pinned`):**
   - Pinning `MUFU.EX2` inside the second half of `QK^T` prevents `ptxas` from sinking it past the online-softmax max-update branch. Non-volatile speculative `ex2` is strictly worse than post-branch `ex2` on both hot and adversarial distributions; `volatile` yields a modest win only when row-max rescales are rare (`~2%`) and must be measured inside full FlashAttention before adopting.

## Actionable Rule
1. In FP8 `P@V` (`sm_89+`), eliminate the `sVt` shared buffer and transpose barrier by feeding `ldmatrix.m8n8.x4.trans.b16` straight into `__byte_perm(0x6420 / 0x7531)`.
2. For overlapping 2-bit/3-bit sliding-window weight bitstreams, reorder groups in-place at load time so each warp reads `BITS` contiguous `u64` words and recovers overlap via one `(lane + 31) & 31` shuffle.
3. Gate speculative `ex2_pinned` on full-kernel end-to-end profiling (check rescale rate); never write non-volatile speculative `ex2` before a max-update branch.

## Verification & Falsifier
- **Silicon + SASS + `ncu` (`RTX 4060 Ti sm_89 @ 2535 MHz`, `CUDA 13.5`):**
  - `FP8 P@V` (`272 × 256t`, `128` reps): `sVt_trans = 0.165 ms (4,096 B SMEM, REG:27, 208 SASS insts, PRMT=2)` -> **`ldsm4t_prmt = 0.125 ms (1.32×, 2,048 B SMEM, REG:26, 192 SASS insts, PRMT=4, LDSM=1, QMMA=2)`**.
  - `tr3_wide K3` (`60 MiB` cold DRAM): `pack_u32 = 0.248 ms (253.9 GB/s)` vs `coal_u64+shfl = 0.244 ms (258.2 GB/s, 1.02×)`; **`ncu` global LD counters:** `pack_u32` = **`1,310,720` req / `3,932,160` sectors** vs **`coal_u64+shfl` = `245,760` req (`5.33×` fewer) / `1,966,080` sectors (`2.00×` fewer)**.
  - `ex2_spec` (`136 × 128t`, `256` tiles): `adv=0 (2% rescale)`: `post = 0.0389 ms`, `nonvol = 0.0399 ms (0.974×)`, `pinned = 0.0379 ms (1.027×)`; `adv=1 (90% rescale)`: `post = 0.0440 ms`, `nonvol = 0.0481 ms (0.915×)`, `pinned = 0.0459 ms (0.960×)`.
- **Falsifier:** On pure streaming DRAM-bound `tr3_wide` scans, `2×` fewer sectors barely moves wall time until LSU/L1TEX becomes the bottleneck; on monotonically rising logits (`>50%` rescales), speculative `ex2_pinned` wastes `MUFU` cycles.

## Pitfalls
- Forgetting `__syncthreads()` after `ldmatrix` when reusing `sVt` in explicit-transpose loops introduces a WAR hazard across iterations (caught cleanly by `faial-drf`).
- Benchmarking `tr3_wide` solely by wall `ms` hides the `5.33×` request / `2.00×` sector reduction until checked via `ncu`.
