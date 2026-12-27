# `anti-licm-volatile-lds-and-hash-spill-barrier`

- **Op:** `gdn.prefill`
- **Bottleneck:** `register-pressure`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** When `ptxas` CSE/LICM hoists loop-invariant SMEM scalars (`float4` per-token parameters) or hash offsets across register-heavy phases (e.g., 64-reg recurrent state or trellis Viterbi), register pressure blows past 255 regs into local-memory `STL`/`LDL` spills; blocking hoisting with `asm volatile("ld.shared.v4.f32 ...")` (or `asm volatile("" : "+r"(x))`) slashes register usage **`255 -> 130` (`-125` regs)**, eliminates **`96 B` stack / `256 B` spills -> `0 B`**, and delivers a **`2.16×` speedup** (`122.04 -> 56.40 us`) on `sm_89`.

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

## Actionable Rule
1. Whenever `gpu_diag.py ptxas-matrix` reports `STACK > 0` / `STL > 0` / `LDL > 0` or `REG` hitting `255` in a multi-phase kernel that holds a large register state array (`>= 32` accumulators) AND re-reads small SMEM tables or recomputable integer offsets across phases:
   - Inspect `nvdisasm --print-life-ranges` to confirm `ptxas` is keeping SMEM values or offsets live across unrelated compute phases.
   - Wrap the re-read SMEM loads in `asm volatile("ld.shared.v4.f32 ...")` (or pin cheap recomputed offsets with `asm volatile("" : "+r"(v))`).
   - Re-verify with `gpu_diag.py ptxas-matrix` (`0 B STACK`, `0 spills`) and benchmark at pinned clocks.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `136 CTAs × 128t`, `__launch_bounds__(128, 2)`, 64 live FP32 accs + 48 `float4` SMEM scalars reused across 2 phases, `64` iters):**
  - Plain C++ `s_sc[k]`: **`255` regs, `96 B` stack frame, `128 B` spill stores, `128 B` spill loads**, **`122.04 us`**.
  - `asm volatile("ld.shared.v4.f32 ...")`: **`130` regs (`-125` regs!), `0 B` stack, `0 B` spill stores, `0 B` spill loads**, **`56.40 us` (`2.16×` speedup!)**.
- **Falsifier:** If `ptxas` already compiles cleanly at `0 B STACK` and does not cross a register occupancy tier (e.g., stays at `<= 64` or `<= 128` regs), adding `asm volatile` SMEM re-reads increases `LDS` MIO traffic unnecessarily and can slightly regress throughput.

## Pitfalls
- Remember `__cvta_generic_to_shared(&s_sc[k])` returns a 32-bit SMEM address (`"r"` constraint); never pass a 64-bit generic pointer directly to `ld.shared`.
- Never pair `asm volatile` SMEM reads with unaligned or bank-conflicted indices; keep `s_sc` 16B-aligned (`float4`) so each volatile reload issues a single conflict-free `LDS.128` (broadcast across warp if uniform).
