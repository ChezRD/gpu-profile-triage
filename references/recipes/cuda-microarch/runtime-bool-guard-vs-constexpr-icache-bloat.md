# `runtime-bool-guard-vs-constexpr-icache-bloat`

- **Op:** `cuda.kernel`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Passing an inactive optional feature as neutral runtime data (`~0ULL` mask, `bool` flag) inside a hot inner device loop inflates registers (`30` vs `10` regs) and executes per-element branches, whereas blindly instantiating `if constexpr` over combinations of minor epilogue flags bloats `.text` (`8x` code size) and triggers `No Instructions` I-cache stalls.

## Mechanism & Math
Two symmetric C++/CUDA specialization errors sit on opposite sides of the compile-time vs runtime boundary:
1. **Runtime neutral-data guard inside hot K-loops (too dynamic):** Implementing an off-by-default feature (e.g., rank-health bitmask, debug check, optional clamp) as a runtime parameter fed neutral data (`mask = ~0ULL`, `enable = false`) forces `nvcc`/`ptxas` to keep the pointer loads, bit-shift/compare predicates, and branch targets alive inside the inner loop unless it can legally unswitch the entire loop. This inflates live register count (e.g., `10 -> 30` regs) and multiplies scalar work by `tokens × K`.
2. **`if constexpr` combinatorial explosion on outer/epilogue flags (too static):** Generating $2^k$ full kernel instantiations across minor epilogue or non-K-loop parameters (`has_bias × has_prequant_scale × has_relu × ...`) multiplies `.text` size $2^k\times$. When combined cubin code exceeds the SM L0/L1 instruction cache (~12–32 KiB per SM sub-partition), isolated single-kernel microbenchmarks stay fast while end-to-end multi-kernel workloads stall on **`Stall No Instructions` (I-cache miss)** — e.g. `164 us -> 968 us` (`5.9x` slowdown) observed in production MoE epilogues. Similarly, in JIT DSLs, marking runtime-varying metadata (`layer_id`, `stride`) as compile-time constants triggers per-value recompilation storms.

## Actionable Rule
1. **Inner K-loop / per-element hot features:** Always specialize with `if constexpr (ENABLE_FEATURE)` (compile-time boolean template) at the launch dispatch boundary (`SWITCH_BOOL`) so the disabled path emits zero instructions and zero extra registers.
2. **Outer / epilogue / non-critical flags:** Do **not** multiply full mainloop instantiations across $2^k$ combinations of minor epilogue options (or drop grid-stride loops in favor of per-shape templates); keep **one** mainloop skeleton and handle minor epilogue pointers (`bias != nullptr`) once outside the K-loop or via branchless predication.
3. **JIT compile-time constants:** Restrict compile-time specialization strictly to tile geometry (`BM, BN, BK`), unroll factors, and data types — pass runtime strides, offsets, and layer IDs as regular kernel arguments.

## Verification & Falsifier
- **Silicon probe (`nvcc 13.x -arch=sm_89 -Xptxas=-v` + `cuobjdump` on RTX 4060 Ti):**
 - `kloop_guard_template<false>` compiled to **`10 registers`** (`384 B cmem[0]`) vs **`30 registers`** (`3.0×` registers, `392 B cmem[0]`) for `kloop_guard_runtime(..., false)` with extra `ULDC.S8`/`LOP3.LUT` mask machinery.
 - `bloated_constexpr_kernel<A,B,C>` (3 booleans) emitted **`8,448 B` `.text`** (`8` distinct ELF functions of `896–1,280 B` each, `8×` code footprint).
- **Falsifier:** Check `cuobjdump -elf` `.text.*` section sizes and `ncu` `WarpStateStats` `smsp__warp_issue_stalled_no_instruction_pct`; high `no_instruction` stall (>10%) in end-to-end traces paired with multi-variant template instantiations confirms I-cache pressure.

## Pitfalls
- Microbenchmarking a single specialized template variant in a tight loop keeps L1I warm and completely hides I-cache thrash; always validate template fan-out under end-to-end multi-layer execution.
