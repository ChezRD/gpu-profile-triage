# `dynamic-slice-alignment-elision-and-store-scalarization-anti`

- **Op:** `cuda.kernel`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Passing unaligned runtime slice offsets into batched copy/epilogue kernels strips the compiler's 16-byte alignment proof, silently scalarizing LDG.E.128/STG.E.128 into 8x LDG.E.U16/STG.E.U16 instructions (24 vs 16 regs, -10.3% BW on sm_89) and erasing launch-batching wins.

## Mechanism & Math
When batching small copy/activation/epilogue kernels or slicing tensors at dynamic runtime offsets (`ptr + start`), `nvcc`/`ptxas` can only coalesce consecutive 16-bit (`__half`/`__nv_bfloat16`) element operations into `LDG.E.128` / `STG.E.128` when the compiler can statically prove both **16-byte alignment** of `ptr + start` and **contiguity**. If `start` is an opaque runtime `int` argument, the compiler assumes worst-case 2-byte alignment and emits 8 separate `LDG.E.U16` + 8 `STG.E.U16` instructions per 16-byte thread chunk, multiplying memory issue instructions 8x, increasing register pressure (8 live scalar registers per vector), and creating MIO/LSU request pressure.

## Actionable Rule
1. Whenever a dynamic slice offset `start` is guaranteed by the host to be a multiple of $D$ elements (e.g., $D = 8$ for FP16/BF16 = 16 B), materialize the divisibility fact explicitly before pointer arithmetic (`const int aligned_start = (start / 8) * 8;` or `(start & ~7)`) and cast to `uint4*` (`((uintptr_t)(ptr + aligned_start) & 15u) == 0u` runtime guard + scalar tail fallback).
2. After batching or fusing any copy/epilogue kernel, run `cuobjdump -sass` and grep for `LDG.E.U16` / `STG.E.U16` / `LDG.E.U8` / `STG.E.U8` inside the main loop — reject any patch that regresses `128`-bit vector width to scalar loads/stores.
3. Also avoid **over-widening or blind unrolling** (`uint2` when unpacking adds extra bit-ops, or `unroll 4 -> 8` inflating register pressure past occupancy cliffs), which trades vector width for register spills or instruction stalls.

## Verification & Falsifier
- **Silicon + SASS probe (`sm_89 @ 2535 MHz`, Probe B, 64 MiB FP16 copy):**
 - `store_slice_unaligned`: SASS emits **8x `LDG.E.U16` + 8x `STG.E.U16`**, `24 regs`, `0.656 ms` (`204.45 GB/s`).
 - `store_slice_aligned_div` (`start = (raw_start / 8) * 8` + `uint4*`): SASS emits **1x `LDG.E.128` + 1x `STG.E.128`**, `16 regs`, `0.589 ms` (**`228.04 GB/s`**, **+11.5% BW**, **8x fewer load/store insts**, **-8 regs**).
- **Falsifier:** Inspecting `cuobjdump -sass` directly proves whether `STG.E.128` survived or silently degraded to `STG.E.U16`.

## Pitfalls
- Materializing `(start / 8) * 8` when a host caller can pass an unaligned `start % 8 != 0` silently truncates the offset; always assert or branch to an unaligned scalar tail when `(uintptr_t)ptr & 15u != 0`.
