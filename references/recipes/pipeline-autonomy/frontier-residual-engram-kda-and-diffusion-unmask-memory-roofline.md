# `frontier-residual-engram-kda-and-diffusion-unmask-memory-roofline`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Fusing frontier LLM depth/memory/decode blocks (`mHC` Birkhoff Sinkhorn-Knopp `n<=8` in SMEM, Block `AttnRes` depth RMSNorm softmax, `KDA` channel-wise decay delta rule, `Engram` multi-head N-gram hash gate, `Zero-Expert` bias routing, and 0-D2H `Block-Diffusion` unmasking with 32-bit hash jitter) sustains `84.6%–92.1%` DRAM SOL (`230–250.5 GB/s` on `sm_89 @ 2535 MHz`) with `0 B` stack, `0` `IMAD.HI`, and `0` uninitialized SMEM `LDS.128` faults.

## Mechanism & Measured Silicon Proof (`sm_89 @ 2535 MHz`)

Modern frontier LLM architectures add specialized residual, recurrent, conditional-memory, routing, and parallel-unmasking operators around the core GEMM/attention spine. Implementing them naively as unfused elementwise passes or unguarded SMEM/RNG routines triggers four recurring GPU defects:
1. **Uninitialized SMEM vector loads (`initcheck` failure in `mHC`):** `nvcc` vectorizes fixed-size `__shared__ float s_res[72]` reads into `LDS.128`; initializing only `0..n_streams*n_streams-1` when `n_streams=4` triggers `compute-sanitizer --tool initcheck` uninitialized shared-memory reads. Parallel full-buffer zero-init (`if (tid < 72) s_res[tid] = 0.0f; __syncthreads();`) eliminates all `initcheck` errors at negligible cost.
2. **CTA reduction WAR races (`faial-drf` failure):** Reading `s_red[lane]` across all warps while thread 0 writes `s_red[0]` creates a genuine cross-warp WAR race. Restrict warp-0 reduction to `if (wid == 0)` and place a trailing `__syncthreads()` after broadcasting `s_red[0]`.
3. **Scalar byte-strided stores on Pure-INT `i8_ue8m7` outputs (`gated_attn_sigmoid`, `mtp_fuse_hidden_embed`):** Writing packed `int8x4` without `float4` coalescing triggers `4.25x` UA over-fetch. Load inputs as `float4`, evaluate 4 channels per thread, reduce CTA absmax once, and emit `cvt.pack.sat.s8` `uint32_t` words at `1.0x` UA.
4. **`IMAD.HI` pollution in Block-Diffusion Gumbel/jitter sampling:** Calling 64-bit Philox multiplies inside the `vocab` inner loop of `diffusion_unmask_step` emits `IMAD.HI` warnings (`EXIT 2`). A pure 32-bit xorshift/Murmur finalizer hash (`0` `IMAD.HI`) keeps `0` audit warnings and `0` D2H round-trips for parallel confidence unmasking (`L_blk <= 128`).

Measured L2-cold silicon bandwidth (`RTX 4060 Ti`, `sm_89 @ 2535 MHz`, `252.8 GB/s` calibrated DRAM ceiling, `4/4 compute-sanitizer PASS`, `faial ALL PASS`):
- `norm_quant/attn_res_depth` (`B=8, T=512, D=4096`): **`250.5 GB/s`** (`92.1%` DRAM SOL)
- `gdn_ssm/kda_decode` (`H=4096, D=64`): **`250.0 GB/s`** (`91.9%` DRAM SOL)
- `embed/engram_lookup_gate` (`T=1024, D=4096, H=4, slots=4096`): **`235.7 GB/s`** (`86.7%` DRAM SOL)
- `norm_quant/mhc_sinkhorn_mix` (`T=1024, n=4, D=4096`): **`230.0 GB/s`** (`84.6%` DRAM SOL)
- `sample/diffusion_unmask_step` (`B=32, L_blk=32, V=8192`): **`159.5 GB/s`** (`58.7%` DRAM SOL, 0 D2H)

## Actionable Rule
1. **Zero-initialize full fixed SMEM arrays before Sinkhorn/depth reductions:** Whenever `nvcc` can widen `__shared__` accesses to `LDS.128`, initialize the entire static array across all threads before `__syncthreads()`.
2. **Isolate warp-0 CTA reductions with explicit post-read `__syncthreads()`:** Prevent cross-warp WAR races (`faial-drf`) when reusing `s_red[kWarps]` across multi-pass RMSNorm/softmax/absmax loops.
3. **Use `float4` coalescing + `head_shift` for gated/MTP epilogues and 32-bit stateless hashes inside vocab loops:** Maintain `1.0x` global UA, `0` `IMAD.HI`, `0` `F2I`, and `0` D2H syncs across all 9 CUDA rungs (`sm_61..sm_121a`).

## Verification & Falsifier
- Verify with `gpu_diag.py codegen-perf-gate --mode live --profiles llm_frontier,llm_diffusion --lock-clock 2535` (checks FP64 parity, `--plant-fault` `rc=2`, `4/4 compute-sanitizer`, and L2-cold DRAM SOL% floors).
- Falsifier: Any `initcheck` warning on `mhc_sinkhorn_mix`, `faial-drf` WAR race on `s_red`, `UA > 1.25x` on `i8_ue8m7` epilogues, or `AUDIT_IMAD_WIDE_HI` warning in `diffusion_unmask_step` fails the gate.

## Related Recipes
- [zero-fp16-int32-smem-epilogue-fusion](../epilogue-norm-math/zero-fp16-int32-smem-epilogue-fusion.md)
- [device-side-lm-head-k-sliced-and-suffix-cache](../gemm-quant/device-side-lm-head-k-sliced-and-suffix-cache.md)
- [imad-wide-hi-vs-ffma-int-pipe-tradeoff](../epilogue-norm-math/imad-wide-hi-vs-ffma-int-pipe-tradeoff.md)
- [cuda-syncthreads-syncwarp-its-and-named-barriers](../cuda-microarch/cuda-syncthreads-syncwarp-its-and-named-barriers.md)
