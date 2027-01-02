---
id: xe1-subgroup-collectives-swar-bfn-and-magic-bias-i8-pack
op: elementwise.epilogue
technique: xe1-simd32-subgroup-reduce-magic-bias-i8-pack-and-swar-bfn-unpack
bottleneck: compute-bound
hardware: Intel Arc / Xe1 (acm-g10 / DG2, IGC 26.44, 0.40 cyc/inst native 3-input `bfn`)
regime: subgroup reductions (`SIMD8/16/32`), activation `float4 -> int8` quantization epilogues, and sub-byte `uint4 -> int8` weight unpacking on Xe1
verdict: WIN
effect: On Xe1, `SIMD32` beats `SIMD16` `1.419x` and `SIMD8` `2.187x` for `sub_group_reduce_add` (`0` SLM, identical ISA to manual `shuffle_xor` at `0.999-1.000x`), native FP32 `sub_group_reduce_max(float)` beats `as_uint(fabs)` `+2.1%`, IEEE `+12582912.0f` magic-bias + `bfn` `int8` packing beats `convert_char4_sat_rte` `1.319x` (`0` `rnde`, bit-exact `diffs=0`), and 3-op borrow-free SWAR `uint4 -> int8` unpack lowers to `2` native `bfn` ops for `2.455x` (`diffs=0`).
model-scope: any fused RMSNorm, quantization epilogue, Hadamard rotation, or 2-7 bit dequantization kernel on Intel Xe1
preconditions: kernel reduces across subgroups, packs FP32 activations into `int8` (`char4`/`uint32`), or unpacks sub-byte unsigned weights into signed two's-complement lanes on Xe1
failure-modes: up to `2.19x` reduction throughput loss from forcing `SIMD8` on non-XMX reduction kernels, `1.32x` epilogue penalty from `convert_char4_sat_rte` (`8 rnde`), and `2.46x` unpack penalty from scalar per-nibble shift-and-mask chains instead of borrow-free SWAR `bfn`
---

## Hardware & Mathematical Mechanism

Warmed (`>= 100 ms`), interleaved `A/B/B/A` microbenchmarks (`N = 262,144`, `512` iters, seeded PRNG, `diffs = 0` bit-exact, `DMESG_DELTA = 0`) and `ocloc disasm` on Intel Arc A750 (`acm-g10` / DG2, IGC `26.44`):

| Kernel Pattern | Baseline (`A`) | Candidate (`B`) | Speedup (`A/B`) | IGC ISA / Bit-Exact Parity |
|---|---|---|---|---|
| `sub_group_reduce_add`: `SIMD8` vs `SIMD16` | `0.2952 ms` (`76` insns) | `0.1917 ms` (`77` insns) | **`1.540x`** | `0` SLM; GRF cross-lane swizzle |
| `sub_group_reduce_add`: `SIMD16` vs **`SIMD32`** | `0.1916 ms` (`77` insns) | **`0.1350 ms` (`92` insns)** | **`1.419x` (`2.187x` vs `SIMD8`)** | `0` SLM; `SIMD32` halves cross-lane overhead per element |
| `sub_group_reduce_add` vs manual `intel_sub_group_shuffle_xor` | `0.1915 / 0.1350 ms` | `0.1916 / 0.1350 ms` | **`0.999-1.000x`** | Identical `77` (`S16`) / `92` (`S32`) insns |
| `sub_group_reduce_max`: `float` vs `as_uint(fabs(x))` | **`0.1894 ms`** (`78` insns) | `0.1934 ms` (`78` insns) | `0.979x` (`+2.1%` FP32 wins) | Opposite of CUDA `sm_80+` `REDUX.MAX`; Xe1 has native FP32 `sel.(gt)` |
| `float4 -> char4` pack: `convert_char4_sat_rte` vs manual `convert_int4_rte` | `0.5021 ms` (`155` insns, `8 rnde`, `0 bfn`) | `0.4150 ms` (`147` insns, `8 rnde`, `4 bfn`) | **`1.210x`** | Builtin emits extra saturation checks; manual packs via `bfn` |
| `float4 -> char4` pack: `convert_char4_sat_rte` vs **`+12582912.0f` magic-bias** | `0.5019 ms` (`155` insns, `8 rnde`) | **`0.3805 ms` (`136` insns, `0 rnde`, `4 bfn`)** | **`1.319x` (`1.091x` vs manual)** | **`diffs = 0` bit-exact** against `convert_int4_rte(clamp(v, -127, 127))` |
| `uint4 -> int8` unpack: scalar shifts vs **3-op SWAR `bfn`** | `0.7014 ms` (`141` insns, `10 bfn`) | **`0.2857 ms` (`101` insns, `2 bfn`)** | **`2.455x`** | **`diffs = 0` bit-exact**; IGC fuses `(w & m1) \| m2` into 1 `bfn` (`0.40 cyc`) |

1. **Zero-`rnde` IEEE Magic-Bias `int8` Quantization Pack (`1.319x`, `diffs = 0`):** Adding `12582912.0f` (`1.5 * 2^23`) to `clamp(v, -127.0f, 127.0f)` rounds-to-nearest-even directly inside the FP32 adder and places the exact 8-bit two's-complement integer in the low byte of the IEEE-754 mantissa. Packing 4 lanes with `(as_uint(c.x) & 0xFFu) | ...` eliminates all `8` `rnde` instructions (`155 -> 136` insns) and uses `4` native `bfn` merges (`0.40 cyc/inst`) for a `1.319x` speedup over `convert_char4_sat_rte`.
2. **Borrow-Free 3-Op SWAR `uint -> int` Unpack (`2.455x`, `diffs = 0`):** For any `k`-bit (`1..7`) packed unsigned lanes (`mask1 = 0x0F0F0F0Fu`, `mask2 = 0x80808080u`, `zp = 0x08080808u` for 4-bit), `(((w & mask1) | mask2) - zp) ^ mask2` prevents cross-lane borrow by setting every lane's MSB before subtraction and flips back to signed two's complement via XOR. IGC `26.44` lowers `(w & mask1) | mask2` straight into a single 3-input **`bfn`** instruction (`21.19 TOPS`, `0.40 cyc/inst`), achieving `2.455x` over scalar nibble unpacking.

## Actionable Rule

1. Prefer `SIMD32` (`intel_reqd_sub_group_size(32)`) over `SIMD16`/`SIMD8` for non-XMX reduction/norm kernels whenever register pressure stays spill-free (`1.42x` over `SIMD16`, `2.19x` over `SIMD8`).
2. Use `sub_group_reduce_add` / `sub_group_reduce_max(float)` directly on Xe1 — do not hand-unroll `shuffle_xor` (`1.000x` identical ISA) and do not cast `fabs(float)` to `uint` for `max` (`-2.1%` slower on Xe1, unlike CUDA `REDUX.MAX`).
3. Replace `convert_char4_sat_rte` in hot quantization epilogues with `clamp(v, -127.0f, 127.0f) + 12582912.0f` + byte pack (`1.32x` faster, `0` `rnde`), and use the 3-op borrow-free SWAR `(((w & mask1) | mask2) - zp) ^ mask2` idiom (`bfn`) for software sub-byte weight unpacking (`2.46x` faster).

## Verification & Falsifier

- Inspect `ocloc disasm` (`gpu_diag.py xe-isa-inspect --grep "bfn|rnde|slm"`) to confirm `0` `slm` ops in subgroup reductions, `0` `rnde` in magic-bias quantization, and native `bfn.0x*` lowering on SWAR masks.
- Verify bit-exact `diffs = 0` parity against `convert_int4_rte(clamp(...))` and scalar unpack on seeded PRNG inputs spanning `[-150, 150]` and full 32-bit patterns.
- **Falsifier:** If `SIMD32` pushes a high-register reduction kernel into register spills (`spill_size > 0`), drop to `SIMD16` (or `256-GRF`) rather than paying scratch traffic.

## Pitfalls

- Porting CUDA's `as_float(sub_group_reduce_max(as_uint(fabs(x))))` trick to Xe1 adds `-2.1%` overhead with zero ISA win because Xe1 already reduces FP32 directly via `sel.(gt)`.
- Passing values outside `[-127.0f, 127.0f]` (or `NaN`) into the `+12582912.0f` magic-bias formula without `clamp` overflows the low 8 mantissa bits; always clamp first.

## Related Recipes

- [xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps](xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md)
- [xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover](xe1-pow2-slm-occupancy-staircase-and-grf128-256-crossover.md)
- [swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant](../epilogue-norm-math/swar-subbyte-uint-to-int-and-sm80-cvt-pack-redux-quant.md)
- [redux-sum-bar-red-split-bar-arv-and-vote-match-collectives](../cuda-microarch/redux-sum-bar-red-split-bar-arv-and-vote-match-collectives.md)
