# `udp-upopc-uflo-mufu-avoidance-sgxt-lea-prmt-and-fp64-seed-sfu`

- **Op:** `cuda.kernel`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Live `sm_89 @ 2535 MHz` silicon proofs across the Uniform Datapath (`UDP`), sub-byte integer unpack, and SFU/FP64 seed math show: true kernel-arg `UDP` (`UPOPC`/`UFLO`/`UBREV`) avoids the `MUFU.EX2` collision (`+0.17%..+2.47%` vs `+19%..+133%` SIMT, `-35%..-44%` runtime under saturation, `5.75x` speedup at `maxrregcount=48` by eliminating `88 B` stack), C++ shift-pair unpack (`IMAD.SHL + LEA.HI.SX32`) beats `bfe.s32` `+41%..+47%`, `PRMT` beats shifts `1.73x` on SoA byte interleave, `MUFU.SQRT` beats `sqrtf` `1.66x` (`<=1 ULP`), `MUFU.{RCP64H,RSQ64H} + 1–2 NR` beats IEEE FP64 `1.12x–2.50x`, and `clock64()` (`CS2R`, `2 cyc` delta) beats `clock()` (`S2UR`, `40 cyc` delta).

## Mechanism & Measured Silicon Matrix (`sm_89 @ 2535 MHz`, `cuobjdump -sass`)

### 1. Uniform Datapath (`UDP`: `UPOPC`/`UFLO`/`UBREV`/`UR`) vs SIMT `MUFU` Collision & Spill Rescue
- **Compiler provenance law (`ptxas 13.5`):** `ptxas` emits `UPOPC`/`UFLO.U32`/`UBREV`/`UPRMT`/`ULOP3`/`UIADD3`/`UISETP`/`USEL` on `UDP` **ONLY when values originate from uniform kernel arguments (`ULDC`)** — NEVER from `__ballot_sync` (`VOTE.ANY` -> SIMT `POPC` on `MUFU`) or `__reduce_or_sync` (`REDUX.OR UR*` -> copied to `R` -> SIMT `MUFU`).
- **Escaping `MUFU.EX2` serialization:**
  - Under `2x IMMA + 2x MUFU.EX2`: `UDP UPOPC` adds **`+0.17%`** and `UPOPC+UFLO+UBREV` adds **`+2.47%`** vs **`+19.05%`** SIMT `POPC` and **`+26.65%`** `__ballot_sync`.
  - Under `MUFU`-saturated `1x IMMA + 2x MUFU.EX2`: SIMT explodes **`+113.1%`** (`1x`), **`+133.3%`** (`__ballot_sync`), **`+240.1%`** (`2x`), whereas `UDP` cuts runtime by **`-35%..-44%`** (`+38.6%` / `+90.1%`).
- **Register-spill elimination (`-maxrregcount=48`, 42 accumulators + 12 uniform strides/masks):** Keeping uniform metadata in `UR` stays at `48 R`, **`0 B` stack** vs `88 B` stack (`160 B` st / `144 B` ld) for thread-variant `R` — **`5.75x` speedup!** *(Caution: dependent `>8`-op `UDP` chains serialize when regs are not spilling — `0.81x` at `-maxrregcount=64`.)*

### 2. Sub-Byte Signed Weight Unpack (`SGXT` vs `IMAD.SHL + LEA.HI.SX32`), `PRMT`, & 64-Bit Carry-Chain
- **Signed `3b` / `5b` unpack (`8` weights from `uint32_t`):**
  - `bfe.s32` at `pos=0` emits 1-inst `SGXT` (`2.00 SMSP-cyc`), but at `pos > 0` emits 2 ALU ops (`SHF + SGXT`).
  - Plain C++ `(int32_t)(v << (32 - pos - W)) >> (32 - W)` fused with accumulation lowers to **`IMAD.SHL + LEA.HI.SX32`**, beating `bfe.s32` by **`+46.8%`** on 8x3b (`2,147.5` vs `1,463.0 Gw/s`, `10.27` vs `15.08 SM-cyc/warp/8w`) and **`+40.9%`** on 8x5b (`2,068.7` vs `1,468.0 Gw/s`).
  - SWAR unpack + `2x IDP.4A` MAC runs in **`13.10–13.47 SM-cyc/warp/8w`** (`0` mismatches).
- **`PRMT.{B4E,ECL,ECR,RC16}` & `LEA` (all native `2.00 SMSP-cyc`):** `PRMT` wins **`1.73x`** on non-contiguous SoA byte interleave (`0x6240`/`0x7351`) and **`1.20x`** on 16-bit broadcast (`0x1010`/`0x7676`), but loses (`0.88x`) on contiguous byte-boundary shifts where `ptxas` fuses `SHF + LEA.HI`.
- **64-bit K-sums (Ozaki / CRT / high-dynamic-range dot):** Fused `IMAD.WIDE.U32 Rd, Ra, Rb, Rd` (`mad.lo.cc + madc.hi`) runs **`2.534 SM-cyc/MAC64`**, **`1.24x` faster** than manually split `IMAD.WIDE(..., RZ) + IADD3 + IMAD.X` (`3.138 SM-cyc/MAC64`).

### 3. Fast SFU (`MUFU.SQRT`), FP64 Seed Math (`MUFU.RCP64H`/`RSQ64H`), & Timers (`CS2R` vs `S2UR`)
- **`sqrt.approx.ftz.f32` (`MUFU.SQRT`):** **`1.66x` faster** than IEEE `sqrtf` (which outlines to `CALL.REL.NOINC` slowpath!), max **`1 ULP`** (`1.0e-7` rel err).
- **`rcp.approx.ftz.f64` (`MUFU.RCP64H`) & `rsqrt.approx.ftz.f64` (`MUFU.RSQ64H`):**
  - `0 NR`: only ~20-bit seed (`9.9e-7` rel err — do NOT use raw!).
  - **1 NR `DFMA`:** ~40-bit accuracy (`~1e-12` rel err) at **`1.59x`** (`1/d`) and **`2.50x`** (`1/sqrt(d)`) vs IEEE FP64.
  - **2 NR `DFMA`:** **`0 ULP` (`1.12x`)** for `1/d` and **`<= 2 ULP` (`1.46x`)** for `1/sqrt(d)` (ideal for 128K RoPE phase / exact LSE / norms).
- **In-kernel cycle timers:** `clock64()` (`CS2R R*, SR_CLOCKLO`) costs **`1.57 SM-cyc/read`** with **`2 cyc`** min back-to-back delta vs 32-bit `clock()` (`S2UR UR*, SR_CLOCKLO`, `2.33 SM-cyc/read`, **`40 cyc` delta**!).

## Actionable Rule
1. **Pass warp-uniform bitmasks, strides, and loop bounds as kernel arguments (`ULDC` -> `UDP`)** so `UPOPC`/`UFLO`/`UBREV` stay off `MUFU` and keep GPRs under occupancy/spill caps (`5.75x` spill rescue at `48 R`); do NOT assume `__ballot_sync` stays on `UDP`.
2. **Unpack signed 3/5/6-bit weights with C++ shift-pairs `(int32_t)(v << s1) >> s2`** (lowers to `IMAD.SHL + LEA.HI.SX32`, `+41%..+47%` over `bfe.s32`), use `PRMT` for SoA byte interleave (`1.73x`) and 16b broadcast (`1.20x`), and let `IMAD.WIDE` fuse 64-bit K-sums (`1.24x` over manual `IADD3+IMAD.X`).
3. **Replace IEEE `sqrtf` with `sqrt.approx.ftz.f32` (`1.66x`, `<=1 ULP`, zero `CALL`), use `MUFU.{RCP64H,RSQ64H} + 1–2 NR` for fast exact FP64 (`1.12x–2.50x`), and always use `clock64()` (`CS2R`) over `clock()` (`S2UR`) for fine cycle profiling.**

## Verification & Falsifier
- Verify `UPOPC`/`UFLO.U32`/`LEA.HI.SX32`/`MUFU.SQRT`/`MUFU.RCP64H`/`CS2R` via `cuobjdump -sass` (`0` numeric errors).
- Falsifier: Avoid `>8`-op dependent `UDP` chains when register pressure is NOT near a spill boundary (`0.81x` serialization at `-maxrregcount=64`); `MUFU.RCP64H`/`RSQ64H` without at least 1 NR step gives only `1e-6` precision.

## Related Recipes
- [unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality](unused-sm-pipes-tmu-hfma2-dfma-popc-and-simd32-sass-reality.md)
- [sm120-256-uniform-regs-indexed-gpr-and-uniform-fp](sm120-256-uniform-regs-indexed-gpr-and-uniform-fp.md)
- [ftz-subnormal-div-sqrt-speedup-vs-underflow-trap](../epilogue-norm-math/ftz-subnormal-div-sqrt-speedup-vs-underflow-trap.md)
