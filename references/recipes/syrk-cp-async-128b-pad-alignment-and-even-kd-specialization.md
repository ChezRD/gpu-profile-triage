# `syrk-cp-async-128b-pad-alignment-and-even-kd-specialization`

- **Op:** `gemm.syrk`
- **Bottleneck:** `smem-bank-conflicts`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Pairing 128-byte-aligned XOR-swizzled `cp.async.cg` SMEM tiles (`kPad = 64` floats = `256 B/row`) with compile-time `<EVEN_KD>` bounds specialization beats both unswizzled `kPad = 64` (`1.09x`, `158.2 us` vs `171.7 us`), generic bounds-checked swizzle (`1.08x`, `170.6 us`), and `+16 B` padded `kPad = 68` (`163.5 us`, which triggers `32%` excessive L2 sectors in NCU).

## Mechanism & Math
In symmetric rank-k updates ($C = A^T A$ for Hessian/Cholesky/calibration matrices) and tiled GEMM using `cp.async.cg.shared.global` (`16 B` direct global-to-SMEM bypass of L1):
1. **128 B row-stride vs `+16 B` padding (`kPad = 64` vs `kPad = 68`):** `cp.async.cg` requires 16-byte alignment on both global and shared pointers. While padding a `64`-float (`256 B`) row by `+4` floats (`kPad = 68`, `272 B/row`) remains 16-byte aligned and avoids XOR index math, it breaks 128-byte cache-line/swizzle alignment across rows (`272 mod 128 = 16`), inflating SMEM footprint and triggering `32%` excessive sectors in NCU while failing to beat a 128B-aligned XOR swizzle (`col_vec = ld_col4 ^ (row & 7)`).
2. **`<EVEN_KD>` compile-time specialization:** When `K % BK == 0` and `D % BN == 0` (true for standard hidden dimensions `1024..14336`), runtime per-vector bounds checks `if (k0 + r < K && col + 3 < D)` inside the inner `cp.async` loader force scalar fallback branches, increase live predicates/registers, and serialize `cp.async` issue. Specializing an `if constexpr (EVEN_KD)` fast path keeps `100%` predicated-free `cp.async.cg` + `float4` stores and raises FMA pipe utilization cleanly without duplicating unrelated logic (`0` accuracy diff).

## Actionable Rule
1. Keep `cp.async.cg` SMEM tile row strides a multiple of `128 B` (`kPad = 64` floats = `256 B` or `32` floats = `128 B`) with `alignas(128)` and XOR bank swizzle (`vec_col ^ (row & 7)`), paired with vectorized `float4` (`LDS.128`) SMEM loads on both operands (`sA` and `sB`) so XOR address math is amortized over 4 floats per load.
2. Dispatch an `if constexpr (EVEN_KD)` fast path when `K % BK == 0 && D % BN == 0` (keeping the generic fallback only for odd tail dimensions) to strip inner-loop bounds checks and scalar edge branches.
3. Verify zero `excessive_sectors` and higher FMA utilization via `gpu_diag.py ncu-capture`.

## Verification & Falsifier
- **Independent `sm_89 @ 2535 MHz` silicon proof** (`SYRK A^T A`, `K = 1536, D = 1024`, `float4` SMEM loads, `cp.async.cg`, `max_diff = 0.00e+00`, `0 B` stack, `faial DRF PASS`, `4/4 sanitize PASS`, `ncu` pinned `2535 MHz`):
  - `kPad=64` (128B, unswizzled, `<EVEN_KD>`): `171.70 us` (NCU `160.1 us`, `SM=58.7%`, `FMA=62.4%`, `barrier=15.9%`, `BC=3,561/0`, `excessive_sectors=0.0%`).
  - `kPad=64` (128B, XOR-swz, generic bounds): `170.56 us` (NCU `172.03 us`, `SM=59.3%`, `FMA=57.9%`, `regs=95`, `BC=3,613/0`).
  - **`kPad=64` (128B, XOR-swz, `<EVEN_KD>`):** **`158.19 us` (`1.08x` vs generic, `1.09x` vs unswizzled; NCU `157.95 us`, `SM=60.1%`, `FMA=63.4%`, `BC=3,019/0`, `excessive_sectors=0.0%`, `MIO=5.0%`)**.
  - `kPad=68` (`+16B` pad, 0 XOR, `<EVEN_KD>`): `163.47 us` (`0.97x` vs swizzled `<EVEN_KD>`, `regs=81`, NCU flags **`excessive_sectors=32.0%`**).
- **Falsifier:** If SMEM reads are **scalar** (`LDS.32` instead of `LDS.128`), per-element XOR arithmetic in the inner `kk` loop can outweigh the bank-conflict saving (our earlier scalar-`sB` probe ran `375.9 us` swizzled vs `359.0 us` padded — `0.95x` regression until `sB` was vectorized to `float4`!). Always pair XOR swizzle with vectorized `LDS.128` / `LDSM`.

## Pitfalls
- Computing XOR swizzle indices on scalar `LDS.32` loads adds `4x` ALU overhead per element and can make swizzled `kPad=64` *slower* than simple `+16B` padding.
- Using `kPad=68` with `cp.async.cg` appears to work (still 16B-aligned) while silently introducing `32%` excessive sectors and wasting SMEM capacity.
