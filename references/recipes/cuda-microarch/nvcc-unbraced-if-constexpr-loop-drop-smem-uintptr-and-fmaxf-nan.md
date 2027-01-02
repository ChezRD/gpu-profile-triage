---
id: nvcc-unbraced-if-constexpr-loop-drop-smem-uintptr-and-fmaxf-nan
op: cuda.kernel
technique: nvcc-if-constexpr-smem-uintptr-fmaxf-nan-and-fp16-bitmask-traps
bottleneck: accuracy-parity
hardware: NVIDIA GPU (CUDA 12.2-13.5, sm_75-sm_120a)
regime: templated CUDA kernels using `if constexpr`, dynamic `__shared__` alignment, `fmaxf` scale reductions, FP16 bit-checks, or `__fdividef`
verdict: ANTI
effect: Unbraced `if constexpr`/`else` loop bodies make NVCC 12.8..13.5 silently delete a following `#pragma unroll` loop (`0` vs `4` `st.global`); `uintptr_t` casts on `__shared__` drop `.shared` space (`LD/ST` vs `LDS/STS`, +7 regs); `fmaxf` silently swallows `NaN`; bitwise-OR `(h1 OR h2) & 0x7c00 == 0x7c00` falsely flags `1.0h` and `2.0h` as `Inf`; `__fdividef` fails 5/64 exact `d/d` identities.
model-scope: any templated CUDA C++17/20 kernel across inference, attention, quantization, and training
preconditions: compiling with NVCC 12.2..13.5 (`-std=c++17`/`c++20`), aligning `extern __shared__` via integer casts, or implementing fast NaN/Inf/scale guards
failure-modes: silent dropped stores with zero compiler warnings, generic memory fallback (`LD.E`/`ST.E`) on shared memory, NaN propagation failure in quantization scales, false-positive Inf aborts in optimizers, and FP16 scale overflow to Inf on small rows
---

## Hardware & Mathematical Mechanism

Seven silent compiler and floating-point traps verified directly on `CUDA 13.5.79` vs `12.4.131` and `RTX 4060 Ti (sm_89)`:

1. **NVCC Unbraced `if constexpr` / `else` Silent Loop Deletion (`NVCC-01`):**
   - On `CUDA 12.8..13.5`, a discarded `if constexpr (A)` (or `else`) whose body is an unbraced `for`/`while`/`do`/`switch` containing `{...}` (or an unbraced `if` wrapping one) causes `nvcc` to silently delete an immediately following `#pragma unroll` / `#pragma nounroll` loop (`st.global = 0` unbraced vs `4` braced on `13.5.79`, and `1` vs `5` for `else`; `12.4.131` preserves `4/4` and `5/5`; `12.2..12.3` deletes ANY following statement). Always wrap `if constexpr` / `else` bodies in `{ ... }`.

2. **`uintptr_t` Round-Trip on `__shared__` Drops `.shared` Address Space (`SMEM-04`):**
   - Aligning `extern __shared__ uint8_t raw[]` via `reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(raw) + 1023u) & ~1023u)` strips the `.shared` address-space tag in `ptxas`, emitting generic `LD`/`ST` (`LD_gen=9, ST_gen=9`, `34` regs, `136` insts) instead of `LDS`/`STS` (`LDS=9, STS=9`, `27` regs, `112` insts). Computing the byte offset via `uint32_t s = __cvta_generic_to_shared(raw); uint32_t off = (1024u - (s & 1023u)) & 1023u; float* sm = reinterpret_cast<float*>(raw + off);` keeps pure `LDS`/`STS`, saves `7` regs, and runs `1.031x` faster with `0.0` diff.

3. **`fmaxf` Silently Swallows `NaN` (Even Under Strict IEEE `-O3`):**
   - IEEE `fmaxf(a, b)` returns the non-`NaN` operand when one input is `NaN`, so `fmaxf(acc, fabsf(x[i]))` hides poisoned rows and produces finite quantization scales from `NaN` inputs. Using unsigned integer bit-max `uint32_t ab = __float_as_uint(v) & 0x7FFFFFFFu; um = (ab > um) ? ab : um;` + `__reduce_max_sync(0xFFFFFFFFu, um)` propagates `NaN` (`> 0x7F800000u`) reliably in 1 instruction (`REDUX.MAX`).

4. **Bitwise OR FP16 `Inf` Check False Positive (`MATH-02`):**
   - Testing two FP16 values with `((h1 | h2) & 0x7c00u) == 0x7c00u` falsely reports `Inf` on finite `1.0h (0x3c00) | 2.0h (0x4000) == 0x7c00`. Test per-lane using `__vcmpeq2(packed & 0x7C007C00u, 0x7C007C00u)` or carry-detect `(((packed & 0x7c007c00u) + 0x04000400u) & 0x80008000u) != 0u`.

5. **Branchless `bad_lsum`, FP16 Scale Overflow, FP32 Round-to-Even, and `__fdividef` Exactness:**
   - Branchless check for non-positive / subnormal / `Inf` / `NaN` normalizer `f`: `((__float_as_uint(f) - 0x00800000u) >= 0x7F000000u)` (exact bitmask `0x3e` across `{1.0, 0.0, subnormal, -1.0, Inf, NaN}`).
   - FP16 quantization scale `448.0f / max` overflows FP16 (`> 65504`) whenever `max < 0.007`; clamp via `fminf(448.0f / mx, 65504.0f)`.
   - FP32 integer addition rounds to even at `2^27`: `134217744.0f + 8.0f == 134217760.0f` (never use `float` counters above `2^24`).
   - `__fdividef(a, b)` fails `5/64` exact `d/d` and `(0.5*d)/d` identities; do not use `__fdividef` where exact `1.0` / `0.5` tie-breaking is required.

## Actionable Rule

1. Always enclose `if constexpr` and its `else` body in `{ ... }` (enforced statically by `NVCC-01_UNBRACED_IF_CONSTEXPR_LOOP`).
2. Never round-trip a `__shared__` pointer through `uintptr_t`; compute alignment offsets via `__cvta_generic_to_shared(raw)` and pointer-add `raw + off` (enforced by `SMEM-04_UINTPTR_SHARED_DROP`).
3. Use `warp_reduce_absmax_nan_u32` (`__float_as_uint(v) & 0x7FFFFFFFu` + `REDUX.MAX`) for scale reductions so `NaN` is never silently masked.
4. Never bitwise-OR two FP16 bit patterns before testing `0x7c00` (enforced by `MATH-02_FP16_INF_BITWISE_OR`); clamp FP16 inverse scales to `65504.0f`.

## Verification & Falsifier

- Run `gpu_diag.py hygiene <src> --strict` to verify `0` hits on `NVCC-01`, `SMEM-04`, and `MATH-02`.
- Inspect `cuobjdump -sass` on dynamic-SMEM kernels to confirm `LDS`/`STS` (and zero generic `LD`/`ST` on SMEM).
- Unit-test quantization scale kernels with a single injected `NAN` element and verify the emitted scale is `NaN`, not finite.

## Pitfalls

- Checking only CUDA `12.4` misses `NVCC-01`, which is dormant in `12.4..12.6` and silently deletes loops in `12.8..13.5` and `12.2..12.3`.
- Casting `um` directly to `float` via `static_cast<float>(um)` instead of `__uint_as_float(um)` corrupts values; always reinterpret bits with `__uint_as_float`.
