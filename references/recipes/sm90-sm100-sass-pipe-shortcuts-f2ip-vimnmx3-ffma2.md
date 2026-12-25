# Cross-Gen SASS Pipe Shortcuts (`F2IP`/`I2FP`, `VIMNMX3`/`VIADDMNMX`, `FMNMX3`, `FFMA2`)

- **ID:** `sm90-sm100-sass-pipe-shortcuts-f2ip-vimnmx3-ffma2`
- **Verdict:** `CONDITIONAL`
- **Backend:** `cuda`
- **Operator:** `sass-opt`
- **Bottleneck:** `epilogue-fusion`
- **Source:** `core`
## Summary
- **Hook:** Modern NVIDIA SASS exposes single-instruction replacements for multi-instruction clamping, packing, conversion, and packed FP32 arithmetic across `sm_80..sm_120`, cutting instruction count and avoiding `$VQ_MUFU` (`mio_pipe`) stalls.
- **When to use:** Hot epilogues, quantizers, clamping/ReLU6/INT8-pack loops, and FP32 scaling loops where `cuobjdump -sass` shows scalar `F2I`/`I2F`, paired `IMIN`+`IMAX` clamps, or back-to-back scalar `FFMA` on `sm_80..sm_120`.
- **When NOT to use:** Do not emit `sm_90+`/`sm_100+` PTX instructions unconditionally in cross-arch kernels without rung gating (`sm_80` lacks `VIMNMX3`, `sm_89`/`sm_90` lack `FFMA2`/`FMNMX3`).

## Verified Cross-Gen Instruction Map
| Target Gen | SASS Opcode | Pipe / Cost | Replaces | Concrete Kernel Use |
|---|---|---|---|---|
| `sm_80+` | `I2FP.F32.{S32,U32}` | `int_pipe` (`2.0 cyc`, `0 VQ_MUFU`) | `I2F` (`mio_pipe`, `$VQ_MUFU`) | Default `(float)int_val` lowering; verify zero `I2F` in SASS |
| `sm_80+` | `F2IP.S8.F32.NTZ` | `int_pipe` (`2.0 cyc`, `0 VQ_MUFU`) | `4× (FMIN+FMAX+F2I) + PRMT` | `cvt.pack.sat.s8.s32.b32` packs 4 floats -> `int8x4` in 2 insts (`0 F2I`, `0 PRMT`) |
| `sm_80+` | `REDUX.MAX` | `int_pipe` (`1 inst`) | `5× SHFL.BFLY + IMAX` | Warp-wide absmax / exponent span for quant & Ozaki ESC |
| `sm_90+` | `VIMNMX3` / `VIADDMNMX` | `int_pipe` (`1 inst`) | `IMIN + IMAX` / `IADD3 + IMIN` | Single-instruction 3-way INT32 clamp (`clamp(x, lo, hi)`) & fused index+clamp |
| `sm_100+` | `FMNMX3` | `int_pipe` (`1 inst`) | `FMNMX + FMNMX` | Single-instruction 3-way FP32 clamp (quant saturation / ReLU6 / clip) |
| `sm_100+` | `FFMA2` / `FADD2` / `FMUL2` | `fmalighter_pipe` (`2× FP32 / inst`) | `2× FFMA` / `2× FADD` / `2× FMUL` | PTX `fma.f32x2` / `add.f32x2` / `mul.f32x2` on 64-bit register pairs halves issue slots & doubles FP32 scalar epilogue density |

## Verification Rule
- On `sm_89`, verify `cuobjdump -sass` contains `0` scalar `F2I`/`I2F` inside `MUFU`-heavy loops via `gpu_diag.py sass-verify <bin> --expect no_scalar_f2i_i2f`.
- On `sm_80+` quantizers, enforce `gpu_diag.py sass-verify <bin> --expect f2ip_pack_s8 redux_warp_max`.
