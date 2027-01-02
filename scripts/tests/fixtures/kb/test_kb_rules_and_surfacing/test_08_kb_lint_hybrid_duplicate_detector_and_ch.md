# `draft-duplicate-bytesum`

- **Op:** `gemv.quant`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Algebraic byte-sum codebook `p = x * 0x83DCD12Du` fused into `dp4a.u32.s32(p, splat(v), acc)` with dual-limb `q2 = q / 254` tightens rel-L2 `583.4x` (`5.339e-3 -> 9.150e-6`) and `dp4a.u32.u32(p, 0x01010101u, 0x6400u)` injects into FP16 `1024.0`.

## Mechanism & Math
Uses `0x83DCD12D`, `0x6400u`, `0x01010101u`, `147.7`, `-10.39`, `dp4a.u32.s32`, and `q2 = q / 254` dual-limb residual int8.

## Actionable Rule
Use `dp4a.u32.u32` for `0x6400u` and `dp4a.u32.s32` for `p * splat(v)`.
