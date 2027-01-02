---
id: nvcc-xptxas-split-compile-gencode-90a-and-nsys-graph-node
op: campaign.method
technique: nvcc-xptxas-split-compile-gencode-nsys-graph-node-and-rotating-pool
bottleneck: measurement
hardware: NVIDIA GPU (CUDA 12.4-13.5, sm_75-sm_120a)
regime: CUDA build-time optimization, cross-architecture compilation, Nsight Systems graph profiling, and cold-L2 microbenchmarking
verdict: CONDITIONAL
effect: `-Xptxas --split-compile=0` speeds compile 1.56x (6.68 -> 4.27 s, 128/128 bit-identical ELF sections) unless overridden by driver `--split-compile 1` (6.48 s); `-gencode=arch=compute_90a,code=sm_90a` avoids 2-pass `-arch=sm_90a`; `nsys --cuda-graph-trace=node` inflates host `cudaGraphLaunch` ~9.7x and GPU +27.5% (use `graph` for wall time); rotating buffer pools (>= 6x L2) avoid flush-kernel launch overhead.
model-scope: any CUDA codebase compiling multi-kernel TUs or benchmarking CUDA Graphs and memory-bound kernels
preconditions: NVCC/ptxas supporting `--split-compile`, `sm_90a`/`sm_100a`/`sm_120a` targets, or `nsys profile` traces containing CUDA Graphs
failure-modes: passing both `--split-compile 1` and `-Xptxas --split-compile=0` silently appends `-split-compile=1` last and negates the speedup; using `--compress-mode=none` on <10 MB binaries bloats size +62% for 0 ms gain; trusting wall-time deltas from `nsys --cuda-graph-trace=node` overstates graph overhead by 27.5% GPU / 9.7x host
---

## Hardware & Mathematical Mechanism

Measured directly on `CUDA 13.5.79` and `RTX 4060 Ti (sm_89 @ 2535 MHz)`:

1. **Pure `-Xptxas --split-compile=0` (`1.56x`, Bit-Identical ELF) vs Driver Override Trap:**
   - On a 64-kernel TU (`sm_89`), `-O3 -Xptxas --split-compile=0` cuts compile time from `6.68 s` to `4.27 s` (**`1.56x`**) with **`128/128` bit-identical** normalized `.text.*` and `.nv.constant*` ELF64 SHA-256 section hashes.
   - Passing NVCC driver `--split-compile 1` alongside `-Xptxas --split-compile=0` causes `nvcc` to append `-split-compile=1` *after* the user's `-Xptxas` flag (`--dryrun` verified), silently reverting compile time to `6.48 s`.
   - Host `-O1` trims another `-10.2%` compile time with identical device SASS.
   - `--compress-mode=none` on a small `3.5 -> 5.8 MB` (`+62%`) binary yields **zero** cold-start benefit (`2.43` vs `2.45 ms`); only consider it on large (`> 10..50+ MB`) fatbins after measuring cold-init latency.

2. **Single-Pass `-gencode=arch=compute_<v>,code=sm_<v>` for `a`/`f` Suffixes:**
   - Passing `-arch=sm_90a` triggers a 2-pass PTX+SASS compilation in `nvcc`, whereas explicit `-gencode=arch=compute_90a,code=sm_90a` (and likewise for `sm_100a`/`sm_120a`/`sm_120f`) compiles in a single pass directly to the target cubin.

3. **`nsys --cuda-graph-trace=node` Observer Inflation (`9.7x` Host / `+27.5%` GPU):**
   - On a 200-node CUDA Graph (`RTX 4060 Ti @ 2535 MHz`): unprofiled GPU event time is `152.78 us`; under `--cuda-graph-trace=graph`, GPU time is `162.00 us` and host `cudaGraphLaunch` is `14.7 us`; under **`--cuda-graph-trace=node`**, GPU time inflates to **`194.79 us` (`+27.5%`)** and host `cudaGraphLaunch` inflates to **`143.2 us` (`9.7x`)**.
   - Use `node` strictly for per-kernel attribution inside graphs, and switch to `--cuda-graph-trace=graph` (or unprofiled CUDA events) for true wall-time A/B comparisons.

4. **Rotating Buffer Pool (`>= 6x L2`) for Zero-Overhead Cold-L2 Microbenchmarks:**
   - For small-kernel cold-L2 microbenchmarks where an explicit read-only L2 flush kernel adds measurement or launch-gap noise (see `cold-l2-read-flush-vs-warm-cache-and-memset-writeback-illusion` for the `5.3x-7.0x` warm-L2 trap), allocate a rotating ring of `N` distinct input buffers whose aggregate footprint is `>= 6x L2` (e.g., `24 x 8 MiB = 192 MiB` on `32 MiB` L2) and advance the buffer slot each iteration so every timed launch reads cold DRAM with zero extra flush launches.

## Actionable Rule

1. Probe `ptxas --help` for `--split-compile` support and pass `-Xptxas --split-compile=0` (NEVER paired with driver `--split-compile 1`), verifying bit-identical `.text.*`/`.nv.constant*` ELF64 SHA-256 hashes when changing build flags.
2. Emit `-gencode=arch=compute_<ver>,code=sm_<ver>` for `a`/`f` suffixes (`sm_90a`, `sm_100a`, `sm_120a`, `sm_120f`).
3. Never report A/B wall-time numbers from `nsys --cuda-graph-trace=node`; use `--cuda-graph-trace=graph` or unprofiled CUDA events for timing and reserve `node` for attribution.
4. For tight microbenchmarks of sub-L2 kernels, rotate across `>= 6x L2` pre-populated input buffers to stay cold-DRAM without extra flush launches.

## Verification & Falsifier

- Compare ELF64 `.text.*`/`.nv.constant*` SHA-256 section counters before and after build-flag changes (`diff_sections == 0`).
- Compare `nsys --cuda-graph-trace=graph` and unprofiled CUDA events against `node` traces to confirm observer overhead is excluded from speedup claims.

## Pitfalls

- Blindly adding `--compress-mode=none` to small libraries wastes `+62%` disk/memory footprint with `0 ms` startup gain.
- Using `N` rotating buffers whose total size is `< 2x L2` still hits warm L2 on wrap-around; ensure `N * buffer_bytes >= 6 * L2`.
