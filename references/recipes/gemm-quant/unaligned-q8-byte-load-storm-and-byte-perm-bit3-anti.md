# `unaligned-q8-byte-load-storm-and-byte-perm-bit3-anti`

- **Op:** `gemm.projection`
- **Bottleneck:** `memory-latency`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Reconstructing unaligned 34-byte `Q8_0` blocks with byte-wise `uint8_t` shift-OR (`34× LDG.E.U8 + 25× PRMT`) is completely masked on cold-DRAM `M=1` GEMV (`260.8 GB/s`) yet loses `2.18×` on L2-warm / batched `IMMA` tile loads (`630.2` vs `1,146.2 GB/s` aligned `u32+__funnelshift_r` vs `1,372.1 GB/s` planar `Q8_0P` `LDG.128`); separately, using CUDA C++ `__byte_perm()` instead of inline PTX `prmt.b32` for bit-3 sign-extension/zero-suppression silently corrupts `64,240 / 65,536` (`98.0%`) quads.

## Mechanism & Math
Two subtle `sm_80..sm_89` compiler/ISA traps frequently slip past cold-DRAM `M=1` smoke benchmarks:
1. **34-byte `Q8_0` / 110-byte `Q3_K` byte-wise load storm (`LDG.E.U8`):** Because `34 % 4 == 2` and `110 % 4 == 2`, every odd quantized block starts at a 2-byte-aligned address. Writing portable byte-by-byte word assembly (`p[0] | (p[1] << 8) | (p[2] << 16) | (p[3] << 24)`) forces `nvcc` to emit **`34× LDG.E.U8` + `25× PRMT`** per 32-element block instead of widening loads. On pure cold-DRAM `M=1` streaming (`> 2× L2`), external DRAM latency hides the LSU/MIO storm so all load widths measure identically (`~260 GB/s`). The moment weights hit L2 or feed batched `IMMA` SMEM staging (`M >= 4`), the `34×` byte-load issue storm chokes L1TEX/LSU bandwidth by **`2.18×`** (`630.2` vs `1,372.1 GB/s`).
2. **CUDA C++ `__byte_perm()` selector bit-3 stripping:** PTX `prmt.b32` generic mode interprets bit 3 of each 4-bit selector nibble as **sign-extension of bit 7** of the selected byte (`0x00` if `< 128`, `0xFF` if `>= 128`) — enabling 6-instruction zero-LUT MXFP4 (`E2M1 -> int8x4`) decoders. CUDA C++'s intrinsic `__byte_perm(a, b, sel)` **masks off bit 3 (`& 0x7777`)**, silently turning negative selectors into positive ones with **zero compiler warnings**, corrupting `64,240 / 65,536` (`98.0%`) 4-nibble quads.

## Actionable Rule
1. **Never** reconstruct `Q8_0` / `Q3_K` words with `uint8_t` byte loops inside hot GEMM/GEMV K-loops. Either:
   - Repack resident weights at load time into **planar 16B-aligned `Q8_0P`** (`int8_t[N, K]` loaded via `LDG.128` + separate `uint16_t[N, K/32]` scales -> **`2.18×` L2 BW**), or
   - For zero-copy raw GGUF blocks, load 4B-aligned `uint32_t` words + **`__funnelshift_r(u[i], u[i+1], shift_bits)`** (`1.82×` L2 BW, `0 LDG.E.U8`, `0 LDG.E.U16`).
2. **Always** use inline PTX `asm("prmt.b32 %0,%1,%2,%3;" ...)` — **never** `__byte_perm()` — whenever a decoder relies on PTX `prmt.b32` bit-3 sign-extension or zero-suppression, and verify exhaustively across all `65,536` 16-bit selectors.

## Verification & Falsifier
- **Silicon probe 1 (`sm_89 @ 2535 MHz`, `Q8_0` GEMV, `0.00e+00` parity diff across all 4 modes):**
  - Cold DRAM (`N=16384, K=4096`, `71.3 MB > 2× L2`): `byte_u8 = 0.273 ms (260.8 GB/s)`, `u16 = 0.273 ms`, `u32+funnelshift = 0.274 ms`, `planar_u128 = 0.274 ms` (cold DRAM completely masks `LDG.E.U8=34`!).
  - L2-warm (`N=2048, K=4096`, `8.9 MB < 32 MB L2`, non-hoisted rotating rows):
    - `byte_u8_loop` (`LDG.E.U8=34, PRMT=25`): `0.453 ms` (`630.2 GB/s`).
    - `u16_pair_load` (`LDG.E.U16=17, PRMT=8`): `0.321 ms` (`889.9 GB/s`, `1.41×`).
    - `u32_funnelshift` (`LDG.E=11, SHF=10`): **`0.249 ms`** (**`1,146.2 GB/s`, `1.82×`**).
    - `planar_q8p_u128` (`LDG.E.128=2/blk`): **`0.208 ms`** (**`1,372.1 GB/s`, `2.18×`**).
- **Silicon probe 2 (exhaustive `65,536`-quad MXFP4 `E2M1 -> int8x4` test on `sm_89`):**
  - Inline PTX `asm("prmt.b32 ...")`: **`0 / 65,536` errors**.
  - CUDA C++ `__byte_perm(...)` with identical operands: **`64,240 / 65,536` errors (`98.0%` silent corruption)**.
- **Silicon probe 3 (non-16 B `Q6_K` `210 B` raw block SMEM stride, `ncu` on `sm_89 @ 2535 MHz`):** Rounding `210 B` to the minimum 16 B-aligned `224 B` stride (`56` words, `gcd(56, 32) = 8`) collides 2-way across rows (`lane >> 2`): **`16,384` `ld` bank conflicts** (`0` `st`). Padding `+16 B` to **`240 B` (`60` words, `gcd(60, 32) = 4`)** drops `ld` bank conflicts cleanly to **`0`** (`0` `st`). *(Note: read offset must remain row-constant; row-varying `((blk_addr & 15) + 3) & ~3` shifts bank alignment and re-introduces `16,384` conflicts.)*
- **Falsifier:** On strictly cold-DRAM `M=1` streaming kernels where `DRAM_BW >= 85%` of peak, repacking `Q8_0` to planar yields `0%` latency gain (though `u32+funnelshift` still eliminates `LDG.E.U8` static audit failures at zero cost).

## Pitfalls
- Benchmarking L2-warm kernels with a loop-invariant row pointer lets `nvcc` hoist `LDG.E.128` out of the `rep` loop (reporting bogus `> 10 TB/s` numbers); always vary `row = (row0 + rep * prime) & (N - 1)` when measuring L2 load throughput.
- Computing `p32 = (const uint32_t*)(addr & ~3)` on the very last block of a row without checking `shift_bits != 0` before loading `p32[9]` can read 2 bytes past the end of the buffer (`memcheck` OOB); guard `u9 = shift_bits ? __ldg(p32 + 9) : 0u`.
