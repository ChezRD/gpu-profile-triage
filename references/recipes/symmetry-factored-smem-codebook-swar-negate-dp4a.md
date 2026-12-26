# `symmetry-factored-smem-codebook-swar-negate-dp4a`

- **Op:** `gemm.quant`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Factoring a 16-bit 4D `int8x4` trellis/VQ codebook (`65,536 x 4 B = 256 KiB`) by `64x` rotational + sign symmetry compresses the table to `1,024 x 4 B = 4 KiB` in `__shared__` memory, decoded directly into a `dp4a.s32.s32` register via `1x shf.r.wrap.b32` + carryless SWAR two's-complement negation (`0x00204081` -> `0x01010101` -> `((x & 0x7F7F7F7F) + m1) ^ (x & 0x80808080)`) for `7.27x` higher throughput than a `256 KiB` L1/L2 LUT (`1,076.9` vs `148.1 Gw/s`, `1,870x` fewer L1TEX global sectors on `sm_89`); pairing non-power-of-2 bitstreams (`5`-bit) with warp-32 pre-swizzled `8 B + 2 B` split-planes cuts L1TEX load sectors `10.0x`, instructions `2.42x`, and registers `38 -> 14`.

## Mechanism & Math
1. **Why 16-bit 4D vector codebooks stall in global/L2 memory:**
   - Trellis, QTIP, and 4D vector-quantization decoders map a 16-bit state `h` (derived from a sliding bitstream window via a 2-round 16-bit bijective xorshift-mul) to 4 signed `int8` weights packed in one `uint32_t`.
   - Materializing the full `65,536`-entry table requires `256 KiB` — too large for `__shared__` memory (`48–100 KiB`/SM) and larger than L1 cache, forcing every lane to issue divergent global `LDG`s that thrash L1/L2 (`71.2M` L1TEX sectors in our `sm_89` probe).
2. **`64x` Symmetry Factorization (`4` cyclic byte rotations `x` `16` sign flips) into `4 KiB` SMEM:**
   - Constraining the 4D codebook to be invariant under all `4` cyclic byte rotations and all `16` per-element sign flips shrinks the base table `64x` to **`s_lut[1024]` (`4,096 B`)**, which fits in SMEM at `>= 6 CTAs/SM` (`31` regs, `0 B` stack).
   - From the 16-bit hashed state `h`, decode `int8x4` directly into a `uint32_t` register with **zero** scalar unpacking and **zero** branches:
     ```cpp
     uint32_t idx  = ((h >> 9) ^ h) & 1023u;
     uint32_t val  = s_lut[idx];                             // 1x LDS.32 (4 KiB SMEM)
     uint32_t rot  = (h >> 11) & 24u;                        // 0, 8, 16, or 24 bits
     asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(val) : "r"(val), "r"(rot));
     uint32_t sb   = (h >> 10) & 15u;                        // 4 per-byte sign bits
     uint32_t m1   = (sb * 0x00204081u) & 0x01010101u;       // spread bit i -> byte i bit 0
     uint32_t x    = (m1 * 0xFFu) ^ val;                     // one's complement where sb[i]==1
     uint32_t w_s8 = ((x & 0x7F7F7F7Fu) + m1) ^ (x & 0x80808080u); // carryless SWAR +1 per byte
     // Feed `w_s8` straight into `dp4a.s32.s32(w_s8, act_s8x4, acc)`!
     ```
   - The carryless SWAR addition `((x & 0x7F7F7F7F) + m1) ^ (x & 0x80808080)` isolates bit 7 of each lane so `+1` can never carry into the next byte, eliminating `12` `PRMT` + `8` extra `SHF` instructions vs scalar byte extraction (`-6.9%` executed instructions, `0` `PRMT`).
3. **Warp-32 Pre-Swizzled Split-Plane Loads for Non-Power-of-2 Bitstreams (`5`-bit):**
   - A `5`-bit weight stream (`10 B/lane` = `320 B/warp`) read contiguously per lane forces uncoalesced byte-wide `LDG.E.U8` (`30x` per chunk) and `38` registers.
   - Pre-swizzling offline into two warp-coalesced planes per `320 B` block — **`256 B` (`uint2` = `8 B/lane` at offset `+0`) + `64 B` (`uint16_t` = `2 B/lane` at offset `+256`)** — replaces `30x LDG.E.U8` with `1x LDG.E.64 + 1x LDG.E.U16`, cutting L1TEX load sectors **`10.0x`** (`20.97M -> 2.10M`), instructions **`2.42x`** (`6.66M -> 2.75M`), and register pressure **`38 -> 14`**, freeing LSU/MIO headroom for `dp4a`/`IMMA` compute.

## Actionable Rule
1. **For 12..16-bit 4D vector/trellis codebooks targeting `dp4a`/`IMMA`:** Design the codebook with `4`-rotation `x` `16`-sign symmetry so the base LUT fits in `<= 4 KiB` SMEM (`int32_t[1024]`), decode directly to `int8x4` via `shf.r.wrap.b32` + `0x00204081` carryless SWAR negation, and keep entries in symmetric `[-127, +127]`.
2. **For non-power-of-2 bitstreams (`5`-bit, `3`-bit):** Pre-swizzle weights offline into warp-32 aligned split-planes (`uint2 + uint16_t` for 5b; `uint32_t + uint16_t` for 3b) rather than issuing byte-wide `LDG.E.U8` loops inside hot GEMV/MoE kernels.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, isolated NCU hardware counters, `136 CTAs x 256t`, `0` errors across exhaustive all-`65,536`-state parity):**
  - **16-bit 4D codebook -> `dp4a` (`512` iters x `16` weights/iter):**
    - `256 KiB` global LUT (`__ldg`): `1,924.6 us` (`4,864,935` cyc, `71,208,770` L1TEX global sectors, `148.1 Gw/s`).
    - `4 KiB` SMEM + scalar byte negate (`12 PRMT`, `33` regs): `279.4 us` (`704,960` cyc, `38,080` global sectors, `64.15M` insts, `6.89x`).
    - **`4 KiB` SMEM + `64x` SWAR negate (`0 PRMT`, `31` regs, `4x SHF.R.W`, `4x IDP.4A`):** **`264.7 us`** (`667,614` cyc, `38,080` global sectors = **`1,870x` less L1TEX global traffic**, `59.69M` insts, **`1,076.9 Gw/s` = `7.27x` faster than 256 KiB global LUT, `1.06x` faster than scalar negate**).
  - **5-bit `67.1 MB` bitstream load (`NCU`):**
    - Byte-wide `LDG.E.U8` (`30x LDG.E.U8`, `38` regs): `20,971,500` L1TEX sectors, `6,658,375` insts (`312.3 us`, `93.8%` DRAM).
    - Warp-32 split-plane `8 B + 2 B` (`1x LDG.E.64 + 1x LDG.E.U16`, `14` regs): **`2,097,150` L1TEX sectors (`10.0x` lower)**, **`2,748,055` insts (`2.42x` fewer)**, `311.3 us` (`94.0%` DRAM).
- **Falsifier:** Confirm `0` mismatches across all `65,536` states (`[-127, +127]` only), inspect SASS for `SHF.R.W` + `IDP.4A` + `0 PRMT` + `0 STACK`, and verify via NCU that random SMEM LUT bank conflicts (`~2.4x` avg on 1024-entry uniform hash) remain well behind DRAM/compute bottlenecks (if a pure algebraic `0`-SMEM hash trellis meets target PPL, prefer algebraic SWAR from `sub5bit-trellis-kv-alt-pipe-unpack-vabsdiff4-prmt-redux-lut`).

## Pitfalls
- **Two's-complement `-128` (`0x80`) overflow:** Negating `-128` in 8-bit two's complement wraps back to `-128` (`0x80`). Restrict every base LUT byte to symmetric `[-127, +127]`.
- **Random-index SMEM bank conflicts:** A `1024`-entry LUT indexed by random hashes incurs ~`2.4x` average SMEM bank conflicts (`5.43M` conflicts over `2.23M` warp lookups in NCU); this is still `7.27x` faster than a `256 KiB` L1/L2 LUT, but do not treat `s_lut[1024]` as zero-conflict if `stall_mio_throttle` dominates.
