# `load-gated-mxfp4-to-int8-prmt-zero-kscale-fold`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** When a weight row's `E8M0` scale spread is `<= 3` octaves (`max_e8m0 - min_e8m0 <= 3`, verified in `<1 ms` at load time after stripping `-0` `0b1000 -> 0`), `MXFP4` (`E2M1 + exp_offset ∈ 0..3`) decodes directly into `int8` (`max 12 << 3 = 96 <= 127`) via two shifted register tables + `PRMT`, eliminating K-loop scale folds (`kScaleK = 0`) for `+43.8%` on `sm_89` (`70.41 -> 101.23 TOPS`, `cos = 1.000000`), whereas unconditional clamping on `>= 4`-octave spikes degrades `rel_l2` `2.2x-3.2x`.

## Mechanism & Math
`MXFP4` stores 4-bit `E2M1` values (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}` = `0.5 × {0, 1, 2, 3, 4, 6, 8, 12}`) with a per-32-element `UE8M0` power-of-two exponent `e[n, g]`. Normally, folding `e[n, g]` every `K=32` inside the GEMM K-loop caps consumer `sm_89` throughput near `~70 TOPS`.

Because `12 << 3 = 96 <= 127` fits inside signed `int8_t`, any row whose group exponents span at most 3 octaves (`exp_offset = e[n, g] - e_min[n] ∈ {0, 1, 2, 3}`) can fold the group scale **directly into the `int8` weight during register unpacking**:
1. **Load-time preparation (`< 1 ms` per layer):**
   - Strip negative zero (`0b1000 -> 0b0000`) — otherwise `(val - flag) ^ mask` evaluates `(0 - 1) ^ 0xFF = 0` or flips sign inconsistently on `-0`.
   - Compute per-channel `e_min[n]` and `spread[n] = e_max[n] - e_min[n]`, folding `2^(e_min[n] - 127) / 2` into the epilogue per-channel scale.
2. **K-loop register decode (`0` SMEM LUT, `0` K-loop `I2FP`/`FFMA`, `kScaleK = 0`):**
   ```cpp
   uint32_t buf1 = 0x03020100u << exp_offset; // {0, 1, 2, 3} << exp_offset
   uint32_t buf2 = 0x0C080604u << exp_offset; // {4, 6, 8, 12} << exp_offset
   uint32_t mag0 = prmt(buf1, buf2, qb & 0x77777777u);
   uint32_t mag1 = prmt(buf1, buf2, (qb & 0x77777777u) >> 16);
   // interleave + branchless two's-complement sign:
   uint32_t flag = (sign_nibbles) & 0x01010101u;
   uint32_t res  = (val - flag) ^ (flag * 0xFFu);
   ```
- **Silicon verification (`sm_89`, `2535 MHz`, `4096^3`, cold `RING=6`, `0 B STACK`, `4x sanitizer PASS`):**
  - Fused `MXFP4 -> INT8` (`kScaleK=0`): **`101.23 TOPS`** (`119 regs`, `64 PRMT`, `0` K-loop `I2FP`/`FFMA`, `FP64 cos = 1.0000000000`, `rel_l2 = 0.00000`), **`+43.8%`** over `Macro-128` (`70.41 TOPS`).

## Actionable Rule
1. Compute per-channel (row-level, **never** per-tensor) `max_row_e8m0_spread = max_n (max_g e[n,g] - min_g e[n,g])` at weight load time.
2. Route layers/rows with `spread <= 3` to the zero-fold `MXFP4 -> INT8` `PRMT` `IMMA` kernel (`+43.8%`, bit-exact `rel_l2 = 0.00000`).
3. Keep layers/rows with intra-row E8M0 spikes `spread >= 4` on exact macro-block FP32 scaling (`Macro-128` / per-group fold).

## Pitfalls & Falsifiers
- **Unconditional clamping on wide intra-row spikes (FP64-verified):** When `5%` of groups within a row spike `+4..+8` octaves above the row baseline, clamping to `range <= 3` degrades `rel_l2` by **`2.2×–3.2×`** (`0.01173..0.02353` vs `0.00363..0.00977` for `Macro-128`).
- **Per-tensor clamping:** Clamping `e_min` across the entire tensor when rows span `3–9` octaves degrades even well-behaved rows (`rel_l2 = 0.00445..0.02165` vs `0.00000` per-channel).
- **Forgetting `-0` stripping:** Leaving `0b1000` in `E2M1` corrupts `(val - flag) ^ mask` sign handling; always sanitize `-0 -> +0` at load time.
