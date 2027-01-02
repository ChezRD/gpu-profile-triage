# `anti-licm-volatile-lds-and-hash-spill-barrier`

- **Op:** `gdn.prefill`
- **Bottleneck:** `register-pressure`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Six `ptxas 12.8..13.5` `0`-spill fixes verified on `sm_89`: (1) returning `struct Acc` by value vs out-param `float acc[4][4]` kills **`20 STL + 20 LDL -> 0`**; (2) anti-LICM `asm volatile("ld.shared.v4.f32 ...")` cuts **`255 -> 130` regs, `96 B -> 0 B` stack, `2.16×` faster** (`122.04 -> 56.40 us`); (3) rolling in-place weight prefetch (`w[i]`) + post-MMA scale/`gsum` deferral (`-16` regs); (4) wave-outer vs block-outer MMA loop inversion (`2×` fewer temp accum GPRs); (5) `template<bool SplitScales>` isolating light paths from runtime branch register-file unioning; (6) `#pragma unroll 1` on runtime-bounded inner loops + zero-SMEM warp-shuffle `STG.E.128` epilogues.

## Mechanism & Math
1. **The `ptxas` CSE/LICM over-hoisting trap:**
   - In multi-phase register-resident kernels — such as chunked Gated DeltaNet TC scans (holding 64 FP32 state regs/lane across phases `(b)`, `(d)`, `(e)`) or 32K-state trellis Viterbi loops (reusing 64 loop-invariant hash offsets) — `ptxas` sees that small SMEM values (`s_sc[0..47]`) or address offsets do not change between phases.
   - Its CSE/LICM pass eagerly caches all of them in live GPRs across the intermediate compute phase to save a few `LDS` instructions (`~24–125` extra live registers).
   - Once total live GPRs exceed the hardware ceiling (`255` regs/thread or `__launch_bounds__` cap), `ptxas` spills the **hot accumulator array** to local memory (`STL`/`LDL` in L1/L2), turning cheap 1-cycle register FMAs into multi-cycle stack traffic!
2. **Compiler-proof anti-hoist barrier:**
   - Replacing plain C++ `float4 s = s_sc[k];` with an inline `asm volatile` SMEM load:
     ```cpp
     uint32_t addr = __cvta_generic_to_shared(&s_sc[k]);
     asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                  : "=f"(s.x), "=f"(s.y), "=f"(s.z), "=f"(s.w) : "r"(addr));
     ```
     (or `asm volatile("" : "+r"(offset));` for cheap loop-invariant ALU hash offsets) prevents `ptxas` from hoisting or CSE-merging the load across phases. Re-reading 16 B from broadcast/conflict-free SMEM costs `~20` cycles once per phase and frees `24..125` registers — keeping the 64-element state array 100% in GPRs (`0 B STACK`, `0 STL/LDL`).
3. **Companion `sm_89` 100 KiB SMEM split-buffer pattern:** In chunked recurrent TC scans where full double-buffering exceeds `sm_89`'s `101,376 B` opt-in SMEM ceiling (`~125 KiB`), double-buffer only tensors needed through the final state update (`k/q`), single-buffer `v/T/P` (`~97.8 KiB`), and kick off `cp.async` for next-chunk `v/T/P` right after the mid-chunk `__syncthreads()` so DMA overlaps the state-update MMAs.
4. **Five additional `ptxas 12.8..13.5` register-spill cliffs & zero-overhead rewrites:**
   - **Out-param `float acc[NOCT][4]` aliasing -> return-by-value `struct Acc`:** Passing caller accumulator arrays by pointer/ref into a non-inlined helper forces `ptxas` to materialize them in local stack (`20 STL + 20 LDL` on `sm_89`); returning `struct Acc { float v[NOCT][4]; };` by value keeps every accumulator in GPRs (`0 STL, 0 LDL`).
   - **Rolling in-place weight prefetch + post-MMA `gsum`/scale deferral (`-16` GPRs):** Inside multi-octet (`NOCT = 3..6`) `IMMA.16832.S8` loops, unpack `w[i]` once across all octets and immediately overwrite `w[i] = __ldg(...)` instead of double-buffering `w2[4]`; init `int32_t c[NOCT][4] = 0` and defer `ds_buf`/`gsum` loads strictly to post-MMA FP32 fold (split `NOCT = 8` into `2 × 4` passes to avoid the 64-accum-reg spill cliff).
   - **Wave-outer vs block-outer MMA loop inversion (`2×` fewer temp accum GPRs):** Inverting `for (blk) { float t[k_mw][k_m][4]; for (mw)... }` to `for (mw) { load scales; for (blk) { float t[k_m][4]; ... } }` and recomputing `(lr, chunk)` from `lane` halves peak temp-accumulator GPRs.
   - **`template <bool SplitScales>` vs runtime `if (w.scales != nullptr)`:** A runtime format branch inside a hot `dp4a` loop unions both register files for the entire kernel; lift it to `template <bool>`.
   - **Ordered range check & `#pragma unroll 1`:** Use `(amax >= k_min) && (amax < __int_as_float(0x7F800000))` (`0` diffs incl. `NaN`/`±Inf`, avoids `LOP3` bitmask temps on CUDA 12.x; `nvcc 13.5` lowers both `isfinite` and ordered compare to `2× FSETP`), add `#pragma unroll 1` on runtime-bounded loops, and gather 4 contiguous rows/token via `__shfl_sync` into `float4` `STG.E.128` (`0 B` SMEM, `4×` fewer store sectors).

## Actionable Rule
1. Whenever `gpu_diag.py ptxas-matrix` reports `STACK > 0` / `STL > 0` / `LDL > 0` or `REG` hitting `255` in a multi-phase kernel that holds a large register state array (`>= 32` accumulators) AND re-reads small SMEM tables or recomputable integer offsets across phases:
   - Inspect `nvdisasm --print-life-ranges` to confirm `ptxas` is keeping SMEM values or offsets live across unrelated compute phases.
   - Wrap the re-read SMEM loads in `asm volatile("ld.shared.v4.f32 ...")` (or pin cheap recomputed offsets with `asm volatile("" : "+r"(v))`).
   - Re-verify with `gpu_diag.py ptxas-matrix` (`0 B STACK`, `0 spills`) and benchmark at pinned clocks.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`):**
  - Anti-LICM (`136 CTAs × 128t`, `__launch_bounds__(128, 2)`, 64 live FP32 accs + 48 `float4` SMEM scalars): plain `s_sc[k]` -> **`255` regs, `96 B` stack, `256 B` spills, `122.04 us`**; `asm volatile("ld.shared.v4.f32 ...")` -> **`130` regs (`-125`), `0 B` stack/spills, `56.40 us` (`2.16×`)**.
  - Out-param vs return-by-value (`cuobjdump -sass` + `sm_89 @ 2535 MHz`, `nvcc 13.5`): `k_acc_outparam(float acc[4][4])` -> **`20 STL + 20 LDL`**; `k_acc_retstruct() -> Acc4x4` -> **`0 STL, 0 LDL`**; timed `512×128t × 1024` `dp4a` loop: `k_acc_outparam(int32_t acc[4][4])` (`37r, 64 B stack`) = **`5.464 ms`** vs `k_acc_retstruct() -> Acc4x4` (`40r, 0 B stack`) = **`0.880 ms` (`6.23×`)** vs `__forceinline__` (`39r, 0 B stack`) = **`0.881 ms`**.
  - Ordered range check vs `isfinite(x)`: **`0` parity diffs** across `{0, subnormal, normal, +Inf, -Inf, NaN}`.
- **Falsifier:** If `ptxas` already compiles cleanly at `0 B STACK` and does not cross a register occupancy tier (e.g., stays at `<= 64` or `<= 128` regs), adding `asm volatile` SMEM re-reads increases `LDS` MIO traffic unnecessarily and can slightly regress throughput.

## Pitfalls
- Remember `__cvta_generic_to_shared(&s_sc[k])` returns a 32-bit SMEM address (`"r"` constraint); never pass a 64-bit generic pointer directly to `ld.shared`.
- Never pair `asm volatile` SMEM reads with unaligned or bank-conflicted indices; keep `s_sc` 16B-aligned (`float4`) so each volatile reload issues a single conflict-free `LDS.128` (broadcast across warp if uniform).
