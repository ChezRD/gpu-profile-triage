# Ozaki Unsigned Sub-Leading Slice Encoding (`s8`/`u8` `IMMA`) & Exponent Span Capacity (ESC)

- **ID:** `ozaki-unsigned-subleading-slices-and-esc-adaptive-precision`
- **Verdict:** `WIN`
- **Backend:** `cuda`
- **Operator:** `gemm`
- **Bottleneck:** `quantization`
- **Source:** `core`
## Summary
- **Hook:** Naive signed-only (`s8`) Ozaki-I slicing wastes 1 sign bit on every sub-leading slice (7 mantissa bits/slice instead of 8). Storing the leading slice as `s8` and all sub-leading slices as `u8` (executed on native `IMMA.16832.S8.U8` / `U8.U8` at identical throughput) reclaims **`+14.3%` mantissa bits per sub-leading slice**, cutting required slices and GEMMs while keeping exact `INT32` accumulation.
- **When to use:** Multi-slice fixed-point GEMM emulation (Ozaki-I / 2-limb / 3-limb INT8 Tensor Core pipelines) where `IMMA` supports mixed `s8`/`u8` operands (`sm_75+`, `mma.sync.aligned.m16n8k32.row.col.s32.{s8,u8}.{s8,u8}.s32`).
- **When NOT to use:** Single-limb symmetric `W8A8` quantization (only 1 slice exists, so sign is required) or CRT modular Ozaki-II where centered residues `[-m/2, m/2]` are already balanced around zero.

## Mechanism & Adaptive Precision Guardrails
1. **Unsigned Sub-Leading Slices (`+1 bit/slice` at 0 cycle cost):**
   - Decompose magnitude $|x| = \sum_{k=0}^{S-1} s_k 2^{e - \text{shift}_k}$ with the sign absorbed into slice 0 (`s8`, 7 magnitude bits + sign) and slices $k \ge 1$ stored as unsigned `u8` (full 8 magnitude bits per slice).
   - Hardware `IMMA.16832` supports all four sign combinations (`S8.S8`, `S8.U8`, `U8.S8`, `U8.U8`) — plus `.satfinite` (`IMMA.16832.U8.U8.SAT`) and `IMMA.16864.{S4.S4,U4.S4,U4.U4}` — as native opcodes at identical latency and TOPS (`sm_89 @ 2535 MHz` 4-acc ILP probe: `168.93-170.84 TOPS` for `k32`, `340.50-341.96 TOPS` for `k64`, `serial_lat = 29.15 cyc` for all 8 variants; zero extra unpacking or sign-correction ALU inside the K-loop).
   - **Beyond Ozaki-I:** Use `U8.S8` for non-negative `P @ V` softmax or ternary `{0, 1, 2}` weights (`dot - z * sum(a)` avoids `__vsub4`), `S8.U8` when the unsigned operand is on the right (`B`) to skip transpose/`SwapAB`, and `U8.U8` for dual-unsigned dot products (eliminates `XOR 0x80808080` `LOP3` in the K-loop and `+128*(sum_a + sum_b) - K*128^2` epilogue bias).
   - **INT32 Overflow Ceiling & `.satfinite` Rule:** Max safe `K` before `INT32_MAX = 2,147,483,647` wraparound drops sharply with unsigned inputs: `S8.S8` (`128*128`) -> **`K <= 131,071`**, `U8.S8`/`S8.U8` (`255*128`) -> **`K <= 65,793`** (`2x` tighter), `U8.U8` (`255*255`) -> **`K <= 33,025`** (`4x` tighter; at `K=33,056` default `U8.U8` silently wraps to `-2,145,500,896`, whereas `.satfinite` clamps cleanly to `INT32_MAX` at 0 throughput penalty).
   - **Never enable `.satfinite` on signed/canceling sums (`S8.S8`, `Ozaki-2`):** Verified on `sm_89` (`INT32_MAX - 100,000 + 516,128 - 520,192 = 2,147,379,583`): modular `WRAP` (mod `2^32`) recovers the exact sum (`2,147,379,583`), whereas `.satfinite` clamps irreversibly at `+INT32_MAX` and permanently corrupts the result (`2,146,963,455`). Restrict `.satfinite` strictly to monotonic non-negative accumulators (`U8.U8`/`U4.U4`) as a sign-flip guard; for exact long-K math, flush `int32` chunks to `int64`/`FP32` (`kScaleK <= 1024`).
   - Across `S` slices, total represented mantissa grows from `7*S` bits to `7 + 8*(S - 1)` bits (saving 1 full slice at FP64-class precision, which cuts triangular slice pairs by ~20–25%).
   - Verify emitted SASS via `gpu_diag.py sass-verify <exe> --expect imma_s8` (accepts all `S8`/`U8`/mixed/optional `.SAT`) or `--expect imma_u8` (requires `U8.S8`/`S8.U8`/`U8.U8`).
2. **Exponent Span Capacity (ESC) & Automatic Dynamic Precision:**
   - Fixed slice counts either under-shoot on skewed/ill-conditioned matrices (high exponent spread across $K$) or over-compute on well-conditioned inference tensors.
   - Compute per-row/per-column max exponent ($\mu_i, \nu_j$) and the active exponent span $\Delta e = \max_k e_{ik} - \min_k e_{ik}$ in the slice-pack prologue (fused with `REDUX.MAX`), then choose the minimum slice count $S$ satisfying $\text{capacity}(S) \ge p_{\text{target}} + \Delta e_{\text{eff}}$ plus NaN/Inf corner-case checks.
   - Keep slice-count selection GPU-resident (zero host D2H sync) or precomputed per-layer for static weights.
