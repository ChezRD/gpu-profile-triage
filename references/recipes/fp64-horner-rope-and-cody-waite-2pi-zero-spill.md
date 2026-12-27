# `fp64-horner-rope-and-cody-waite-2pi-zero-spill`

- **Op:** `rope`
- **Bottleneck:** `register-pressure`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Replacing CUDA `libm` `pow(double)` + `sincos(double)` inside fused RoPE/QK-norm/KV-pack kernels with an inline degree-10 FP64 Horner `exp(u)` + `(k << 52)` exponent shift and 2-word Cody-Waite $2\pi$ reduction feeding hardware `__sincosf` eliminates **`40 -> 0 B` stack frame**, drops registers **`30 -> 24`**, runs **`2.10×` faster** (`1751.5 -> 833.0 us` on `sm_89 @ 2535 MHz`), and holds **`5.03e-7` max error at `pos = 1,048,576`** (vs catastrophic **`6.35e-2` phase drift** in FP32 `powf + __sincosf`)!

## Mechanism & Math
1. **Why `libm` FP64 blows fused kernels while FP32 drifts at long context:**
   - At `pos = 1,048,576` (`1M` context), FP32 `powf(theta, -2*pair/D)` and `pos * freq` lose phase precision (`max abs err = 6.35e-2` rad — corrupting long-context attention recall).
   - Calling CUDA `libm` `pow(double)` and `sincos(double)` fixes accuracy, but drags full Payne-Hanek range-reduction tables into the kernel, forcing **`40 B` local stack frame** (`STL`/`LDL` spills under `__launch_bounds__(256, 2)`) and slow FP64 slowpaths (`1751.5 us`).
2. **Inline zero-spill FP64 inverse frequency (`rope_base_inv_freq_f64`):**
   - Precompute host/CTA scalar `b = -2.0 * log2(theta) / D`.
   - Decompose `x = (double)pair * b = k + r` with `k = rint(x) ∈ [-1020, 1020]`, `u = (x - k) * ln(2)`.
   - Evaluate the degree-10 Taylor polynomial $p(u) = \sum_{j=0}^{10} u^j / j!$ with FP64 `fma`, then add `((long long)k << 52)` directly to the IEEE-754 exponent bits via `__double_as_longlong` / `__longlong_as_double` (`< 3e-13` relative error, `0` `libm` calls, `0 B` stack).
3. **Two-word FP64 Cody-Waite $2\pi$ reduction into hardware FP32 SFU (`sincos_cody_waite_f64`):**
   - Compute `turns = rint(angle * (1 / 2π))` and residual `rem = fma(-turns, kTwoPiLo, fma(-turns, kTwoPiHi, angle))` with `kTwoPiHi = 6.283185307179586231995926937088370323` and `kTwoPiLo = 2.449293598294706414186259899374837453e-16`.
   - Cast `rem ∈ [-π, π]` to `float` and feed hardware `__sincosf((float)rem, &s, &c)` (`MUFU.SIN`/`MUFU.COS`).

## Actionable Rule
- Never call `libm` `pow(double)` or `sincos(double)` inside fused QK-norm + RoPE + KV-pack kernels, and never use FP32 `powf` + `__sincosf` beyond `8K` context.
- Use inline degree-10 FP64 Horner `exp2` + `(k << 52)` exponent shift + 2-word Cody-Waite $2\pi$ reduction -> `__sincosf`, verifying `0 bytes stack frame` in `ptxas -v`.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`, `32,768` heads × `D=128`, `pos = 1,048,576`, `theta = 1e6`, `__launch_bounds__(256, 2)`):**
  - `libm pow(double) + sincos(double)`: **`40 B` stack frame**, `30` regs, **`1751.5 us`**.
  - FP32 `powf + __sincosf`: `0 B` stack, `16` regs, `45.3 us`, **max abs err = `6.348e-2`** (unusable at 1M context!).
  - Inline FP64 Horner + Cody-Waite + `__sincosf`: **`0 B` stack frame**, **`24` regs**, **`833.0 us` (`2.10×` faster than `libm`)**, **max abs err = `5.028e-7`** (`126,000×` tighter than FP32!).
- **Falsifier:** If `theta` and `D` are fixed and `inv_freq[D/2]` is already precomputed in constant/global memory (just `512 B` for `D=128`), load `inv_freq[pair]` directly and keep only the 2-word Cody-Waite $2\pi$ reduction + `__sincosf` (even faster, zero FP64 Horner cost!).

## Pitfalls
- Ensure `k = rint(x)` stays strictly inside `[-1020, 1020]` so adding `(k << 52)` never overflows or underflows the FP64 exponent field (`1..2046`).
- On YaRN/NTK-scaled RoPE with per-pair ramp interpolation, compute `base_inv_freq` via the Horner helper first and apply the smooth ramp in FP64 before multiplying by `pos`.
