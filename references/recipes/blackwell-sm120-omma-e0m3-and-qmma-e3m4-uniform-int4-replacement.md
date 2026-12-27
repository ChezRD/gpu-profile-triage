# `blackwell-sm120-omma-e0m3-and-qmma-e3m4-uniform-int4-replacement`

- **Op:** `gemm.projection`
- **Bottleneck:** `kernel-selection`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** On consumer Blackwell (`sm_120a`/`sm_121a`, where `IMMA.S4` was removed), `OMMA` (`opcode 0x47f`, bits `78`/`79`) supports undocumented uniform 4-bit sign-magnitude `Float4E0M3` (`{0, ±1..±7}`) at full 2x FP4 Tensor Core throughput strictly with `scale_vec::4X` (patching `2X` bit `83` faults at launch), and `QMMA` (`0x47a`/`0x27a`) supports `Float8E3M4` (`max 30.0`, exact `INT5`/`INT6`); **CRITICAL:** `nvcc 13.5` embeds `.nv.capmerc.<text>` Mercury capsules (`ELF sh_type == 0x70000016`, `02 5a 14 26` OMMA records) allowing driver JIT to regenerate `.text` and **silently wipe `.text`-only patches** unless `.nv.capmerc.*` is dual-patched in lockstep!

## Mechanism & Math
Consumer Blackwell (`sm_120a`/`sm_121a`) drops `IMMA.16864.S4` while providing 2×-throughput block-scaled FP4 (`OMMA`, `opcode 0x47f`) and FP8 (`QMMA`, `opcode 0x47a`/`0x27a`) Tensor Cores. Public PTX exposes only `E2M1` (`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`) and `E4M3`/`E5M2`, which have non-uniform spacing and cannot represent uniform signed 4-bit integers (`{0, ±1..±7}`) or exact 5/6-bit integers without dequantization.

Hardware encodings present in `sm_100`/`sm_103`/`sm_120`/`sm_121` silicon (in-place 128-bit SASS bitfield rewrite):
- **`Float4E0M3` (uniform 4-bit sign-magnitude `{0, ±1..±7}`, step `1.0`, max `7.0`):**
  - `OMMA` (`opcode 0x47f`): flip bit `78` (A operand) and/or bit `79` (B operand) from `0 -> 1` (`E2M1 -> E0M3`).
  - **Hard encoding constraint:** Legal **ONLY** with `scale_vec::4X` (`bit 120`, `group_size = 16`). If `bit 83 == 1` (`scale_vec::2X`), the encoding is illegal and faults at launch — patcher MUST fail closed!
  - `F2FP` conversion (`opcode 0x23e`): when `(b76, b85, b86, b87) == (1, 1, 0, 0)` (`E2M1` downcast), clear `bit 76 -> 0` for `E0M3`.
- **`Float8E3M4` (8-bit float with 4 mantissa bits, max `30.0`, exact `INT5`/`INT6`):**
  - `QMMA` (`opcode 0x47a` / `0x27a`): rewrite A field `{78, 82, 83}` from `1,0,0` (`E5M2`) to `0,1,0` (`E3M4`) and/or B field `{79, 84, 85}` from `1,0,0` to `0,1,0`.
  - `F2FP` (`opcode 0x23e`): when `(b76, b85, b86, b87) == (0, 0, 0, 1)` (`E5M2` downcast), set `bit 85 -> 1` for `E3M4`.
- **Blackwell Mercury capsule (`.nv.capmerc.<text>`) silent patch reversion (`nvcc 13.5 -arch=sm_120a` verified):**
  - Every `sm_120a` cubin emits `.nv.capmerc.text.<sym>` (`ELF sh_type == LOPROC+0x16 == 0x70000016`, header `{uint32 text_shndx, magic = 0xc0000001, uint32 bitmap_bits}`, 32-bit-padded bitmap, and 32-byte Mercury records prefixed `02 5a <variant> 26` — verified `02 5a 14 26` at `0x5e60` in `nvcc 13.5` `OMMA.SF` cubin).
  - At `cuModuleLoad`, the driver can re-emit `.text` from Mercury, **silently reverting `.text`-only patches** back to `E2M1`/`E5M2` with zero error! Dual-patcher must scan `.text` opcodes in strict 1-to-1 lockstep with Mercury records (`0x27a -> variant 0x1a (57, 61)`, `0x47a -> 0x16 (63, 67)`, `0x47f -> 0x14 (62, 65)`), verify format bits (`d[p+5]==0`, `(d[p+6]&0x7f)==(is_omma?0:1)`), and patch **both** `.nv.capmerc.<text>` and `.text` (fail-closed on any count/bit mismatch).

## Actionable Rule
1. On `sm_120a`/`sm_121a`, consider `OMMA E0M3` (`scale_vec::4X`) as the uniform 4-bit integer replacement for removed `IMMA.S4`, and `QMMA E3M4` for exact `INT5`/`INT6` weights.
2. Enforce **three hard fail-closed guards**:
   - Reject `scale_vec::2X` (`bit 83 == 1`) at patch time (`rc != 0`).
   - Explicitly exclude `sm_107` (raises `ILLEGAL_INSTRUCTION`) and any non-allowlisted SM.
   - Execute a 1-warp startup self-test on real silicon checking `{0, ±1..±7}` exact dot-product parity, falling back cleanly to `IMMA.S8` on any mismatch or driver change.
3. Run all `nvdisasm`/`ptxas`/SASS-audit gates **before** patching the cubin.

## Pitfalls & Falsifiers
- **Assuming `sm >= 100` uniformity:** `sm_107` faults on patched `E0M3`/`E3M4` encodings; always whitelist exact verified SMs (`sm_100`, `sm_103`, `sm_120`, `sm_121`) + runtime probe.
- **Sign-magnitude `-0` (`0b1000`) vs two's-complement `-8`:** `E0M3` represents `[-7, +7]` symmetrically (no `-8`), so asymmetric `[-8, +7]` weights must either clamp `-8 -> -7` or shift via zero-point.
