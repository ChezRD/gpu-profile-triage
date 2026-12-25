# `ternary-5trit-base3-mul-and-unsigned-dp4a-gsum`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Register-only `* 3` + `PRMT` decoding of fixed-point 5-trit/byte ternary weights combined with unsigned `dp4a.u32.s32` and a per-group integer activation sum `isum` subtraction eliminates `/3 %3` (`81 -> 26` SASS ops), SMEM LUT bank conflicts, and per-quad `__vsub4` bias ops bit-exactly.

## Mechanism & Math
Packing 5 trits into 1 byte ($3^5 = 243 \le 256$) using fixed-point quantization $b = \lfloor (k \cdot 256 + 242) / 243 \rfloor$ for $k = \sum_{t=0}^4 d_t 3^{4-t} \in [0, 242]$ guarantees $\lfloor (b \cdot 3) / 256 \rfloor = d_0$ and $((b \cdot 3) \bmod 256)$ feeds the next trit identically for all 243 states. Splitting 4 packed bytes into two 16-bit-lane registers (`__byte_perm(packed, 0, 0x4140)` and `0x4342`) lets 5 iterations of `w = v * 3; v = w & 0x00ff00ffu; trits = __byte_perm(wl, wh, 0x7531)` extract 4 unsigned `{0, 1, 2}` trits per cycle into a `uint32_t` register (`0` SMEM, `0` divisions, `0` `LDS` conflicts).
Furthermore, keeping codes unsigned $q_i \in \{0, 1, 2\}$ (or 1-bit $\{0, 1\}$) and invoking `dp4a.u32.s32(u8_codes, s8_acts, acc)` avoids `__vsub4(trits, 0x01010101)` on every quad:
$$\sum_{i=0}^{G-1} (q_i - 1)\,a_i = \sum_{i=0}^{G-1} q_i a_i - \sum_{i=0}^{G-1} a_i$$
Precomputing the exact integer activation sum `isum = sum(a_i)` once during activation quantization (`int16` packed beside the group scale) subtracts `isum` in `int32` once per 32/64/128-element group with zero mantissa loss.

## Actionable Rule
1. Encode 5-trit bytes offline as `(k * 256 + 242) // 243` (never raw `k`), and decode in registers via `__byte_perm(..., 0x4140/0x4342)` + `* 3 & 0x00ff00ff` + `__byte_perm(..., 0x7531)`.
2. Accumulate raw unsigned `{0, 1, 2}` (or 1-bit `{0, 1}` with `2 * dot - isum`) via `dp4a.u32.s32` and subtract `isum` in `int32` once per group before multiplying by `w_scale * a_scale`.

## Verification & Falsifier
- **Empirical probe:** `/3 %3` emits **81** instructions (`IMAD 0x2f69/0xaaab/0xe38f`, `SHF`); 256-entry SMEM LUT emits `BAR.SYNC + STS + 4x LDS.32`; `* 3 + PRMT + dp4a.u32.s32` uses **0 SMEM, 0 `BAR.SYNC`, 0 `LDS`**, `19 regs`, `0 B stack`.
- **Empirical probe:** `(k * 256 + 242) // 243` decodes **243/243** 5-trit tuples bijectively (`offset=0` fails at `1/243`).
- **Falsifier:** Storing raw `k in 0..242` instead of `ceil(256*k/243)` breaks `* 3` decoding on 13 of 243 codes.

## Pitfalls
- Applying `isum` subtraction in float after multiplying by scale loses ~10 mantissa bits and breaks `M=1 == M>1` exactness; always subtract `isum` in `int32` before `I2FP`/`FFMA`.
