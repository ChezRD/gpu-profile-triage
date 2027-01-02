# Ozaki Scheme II CRT Coprime Moduli & `FMA` Magic-Bias Centered Modulo (`+68.9%` vs `% m`)

- **ID:** `ozaki2-crt-coprime-moduli-and-fma-magic-mod-reduction`
- **Verdict:** `WIN`
- **Backend:** `cuda`
- **Operator:** `gemm`
- **Bottleneck:** `quantization`
- **Source:** `core`
## Summary
- **Hook:** Ozaki Scheme II replaces $O(S^2)$ Ozaki-I triangular slice GEMMs with $O(S)$ independent modular GEMMs modulo pairwise coprime $m_i \le 256$ reconstructed via the Chinese Remainder Theorem (CRT). Replacing native integer `x % m_i` (`IMAD.HI` = 4 cyc) with `FFMA` magic-bias centered reduction (`12582912.0f`, `0 IMAD.HI`, `0 F2I`) speeds up modular conversion by **`+68.9%`** on `sm_89` while directly producing signed `INT8` residues in $[-\lfloor m_i/2 \rfloor, \lfloor m_i/2 \rfloor]$.
- **When to use:** High-precision (FP32/FP64) GEMM emulation on INT8/FP8/FP6/FP4 Tensor Cores (consumer `sm_86`/`sm_89`/`sm_120` where FP64/FP32 Tensor Core throughput is 1:64 or absent), and any hot kernel performing constant-divisor modulo `x mod m` for exact integers $|x| < 2^{23}$.
- **When NOT to use:** For $|x| \ge 2^{23}$ where `float` loses exact integer representation (use `int64`/double-word Barrett or block-K splitting), or tall-and-skinny / small `M=1` GEMV shapes that are DRAM-bandwidth-bound.

## Mechanism & Hardware Bounds
1. **Coprime Moduli & Exact Accumulation Bounds:**
   - Choose the largest pairwise coprime moduli $2 \le m_i \le 256$: e.g. for $s = 16$, $m = (256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191)$.
   - Modulo `256` wraps `128` to `-128` in `INT8` without error because $128 \equiv -128 \pmod{256}$.
   - INT32 Tensor Core accumulation is exact with zero overflow whenever $n_m r_m^2 K \le 2^{31} - 1$ ($K < 2^{17}$ for single-GEMM `INT8` with $r_m \le 128$). **Never enable `.satfinite` on CRT/Ozaki-II `IMMA` accumulators** — CRT modular reconstruction requires associative `WRAP` (mod `2^32`); irreversible clamping at `±INT32_MAX` breaks modular equivalence permanently.
   - CRT recovers $A' B'$ exactly when the modulus product satisfies $P_{\mathcal{M}} = \prod_i m_i > 2 K B_A B_B$ ($P_{\mathcal{M}} > K \cdot 2^{107}$ for FP64: `s = 16` INT8 GEMMs vs `28..35` in Ozaki-I).
   - For sub-8-bit Tensor Cores (FP8 `E4M3`, FP6 `E2M3`, FP4 `E2M1`), combinatorial selection over $(m_i, \text{limb-channel})$ minimizes total GEMM count; note Blackwell `INT4` runs at the `INT8` rate, making `FP4`/`FP6`/`FP8` the preferred high-throughput units on `sm_100`/`sm_120`.
2. **Fast Centered Modulo in `FFMA` (`0 IMAD.HI`, `0 F2I`):**
   ```cpp
   // Exact centered residue r in [-floor(m/2), floor(m/2)] for integer |xf| < 2^23:
   constexpr float INV_M = 1.0f / float(M);
   float q = __fmaf_rn(xf, INV_M, 12582912.0f) - 12582912.0f; // round-to-nearest-even, 0 F2I
   float r = __fmaf_rn(-q, float(M), xf);
   ```
   Then pack 4 centered residues straight into `int8x4` via `F2IP` (`cvt.pack.sat.s8.f32`), keeping `$VQ_MUFU` at zero.

## Silicon Verification (`sm_89`, RTX 4060 Ti @ 2535 MHz, `nvcc 13.4`)
- `MOD253 native x % 253` (`2 IMAD.HI + 3 IMAD + 5 IADD3`): `862.32 Gops/s` (`0.156 ms`).
- **`MOD253 FMA magic (0 F2I, 0 IMAD.HI)`** (`4 FFMA + 6 FADD` per 2 ops): **`1456.36 Gops/s` (`+68.9%`, `0.092 ms`)**, **`0 / 262,144` errors** vs exact integer modulo.
- **Anti-pattern (`MOD255 bit-fold`):** `(x & 0xFF) + ((x >> 8) & 0xFF) + (x >> 16)` emits `8 LOP3 + 7 IADD3 + 2 SHF` on the half-rate `INT32` pipe and **regresses `-47.9%`** (`448.88 Gops/s`).
- Verify emitted SASS with `gpu_diag.py sass-verify <bin> --expect fma_magic_mod`.
