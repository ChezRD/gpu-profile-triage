# `copy-stream-sparse-events-deep-ring-and-memcpy-batch-crossover`

- **Op:** `moe.offload`
- **Bottleneck:** `io-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** CUDA 13+ `cudaMemcpyBatchAsync` slashes host submission overhead **`2.91–4.96×`** across all sizes, translating into real **`2.16×` / `1.36×`** wall-time speedups for small copies (`4 KiB / 32 KiB`) yet hitting a **PCIe wire wall (`0.87–1.11×`) at `>= 256 KiB..2 MiB`**; meanwhile, **zero-copy multi-size pinned pointer rotation** cuts `30 × 2 MiB` VRAM↔RAM expert exchange commits **`1.79×` (`8.67 -> 4.85 ms`, `-3.82 ms`)** on `sm_89`, and copy-stream sparse events (`1`/batch vs `1`/copy) are critical on WDDM (`-10..14%`) while nearly neutral on Linux (`10.59 -> 10.50 ms`).

## Mechanism & Math
1. **`cudaMemcpyBatchAsync` submit-vs-wire crossover (`CUDA 13.0+`):**
   - Submitting `N = 64` disjoint pinned H2D copies in a `cudaMemcpyAsync` loop spends `~86–104 us` in host CUDA driver calls. `cudaMemcpyBatchAsync` (with `cudaMemcpyFlagPreferOverlapWithCompute`) collapses all `64` copies into a single driver call (`20.9–32.3 us` = **`2.91–4.96×` faster host submission**).
   - **Wall-time crossover:** When total payload is small (`64 × 4 KiB = 256 KiB` or `64 × 32 KiB = 2 MiB`), driver submission overhead is `40–89%` of total duration, so `cudaMemcpyBatchAsync` delivers **`1.36–2.16×` real wall-time speedup**. Once per-copy payload reaches **`>= 256 KiB..2 MiB`** (`16–128 MiB` total over `~13.3 GB/s` PCIe Gen4 x8), PCIe wire transit dominates (`3–11 ms`) and batching yields **`~0–11%`** (or slight `-13%` at `256 KiB` due to delayed pipeline start!) — never expect E2E miracles from `cudaMemcpyBatchAsync` alone on multi-MB MoE experts!
2. **Zero-copy multi-size exchange buffer rotation (`WIN`):**
   - When swapping `30 × 2 MiB` evicted VRAM experts back into a pinned+mapped host complement, D2H-copying into a temporary buffer and then `memcpy`-ing into the vacated host slot burns `3.82 ms` of host DDR bandwidth on the decode thread.
   - Because same-layer experts share identical byte sizes, keeping `N_swaps` spare pinned+mapped buffers **per distinct layer block size** allows commit to atomically swap pointers (`std::swap(slot_ptr[i], temp_ptr[i])`) with **0 bytes of host `memcpy`**, cutting total swap window time **`8.67 -> 4.85 ms` (`1.79×`)**.
3. **Copy-stream sparse events & deep staging rings (WDDM vs Linux):**
   - Because copies on a single copy stream execute strictly in order, recording 1 event per `B`-expert batch (on the last copy) instead of 1 event per copy is 100% semantically identical. On Windows WDDM (where every `cudaEventRecord` triggers an `~84 us` command-queue flush), sparse events + widening staging rings (`32 -> 256` slots) + bounded-depth (`16`) router-filtered dropping cut prefill `-33% to -52%`. On Linux bare-metal (low-overhead `~0.4 us` events), sparse events save only `~1%` (`10.59 -> 10.50 ms`), so focus Linux effort on **zero-copy rotation**, **deep ring overlap**, and **in-place PCIe miss admission** (writing cold misses straight into the coldest unrouted VRAM victim slot at `0` extra PCIe bytes).

## Actionable Rule
1. Use `cudaMemcpyBatchAsync` (`CUDA 13+`) for **high-count, small-payload** (`<= 64 KiB`, e.g., scattered KV pages, metadata, small expert slices) or host-CPU-starved pipelines (`1.36–2.16×` wall win). Do **not** rely on it to speed up wire-bound `>= 1 MiB` expert transfers.
2. Replace `D2H -> temp + host memcpy(slot, temp)` during VRAM↔RAM MoE expert exchange with **per-size-class zero-copy pinned pointer rotation** (`1.79×` faster commit, `0 B` host `memcpy`).
3. Always record **1 event per batch** (never per-copy) on in-order copy streams and size H2D staging rings deep enough (`>= 128–256` slots) so the copy engine never stalls waiting on compute `2` groups back — mandatory for Windows WDDM and free hygiene on Linux.
4. **Decouple MoE VRAM↔RAM staging-ring workers from CUDA via CP Stream MemOps v2 (`sm_89`, CUDA 13.5):** Instead of forcing CPU prefetch/offload threads to stay attached to CUDA calling `cudaEventSynchronize`, coordinate ring `head`/`tail` and bank-free/ready slots in `cudaHostAllocMapped` (or `cuMemHostRegister`) RAM using GPU Command Processor `cuStreamWriteValue32/64` + `cuStreamWaitValue32/64` + `CU_STREAM_MEM_OP_ATOMIC_REDUCTION` (`2.99 us/rt` pure doorbell, `6.14–7.24 us/rt` full verified handoff, `0` SM threads, `0` events, `0` stale L2, `0.995x` IMMA impact, works even when `EnableStreamMemOPs=0`). For sleeping CPU I/O workers (`0%` idle CPU), wake them via `cuLaunchHostFunc_v2(..., CU_HOST_TASK_SPINWAIT)` + `futex_wake` on a side notify stream (`18.64 us/rt`, `0.3%` idle CPU; [cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy](../pipeline-autonomy/cuda-cp-stream-memops-hostfunc-v2-spinwait-and-graph-autonomy.md)).

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89`, CUDA 13.5, PCIe Gen4 x8 `~13.3 GB/s`, Linux):**
  - `cudaMemcpyAsync` loop vs `cudaMemcpyBatchAsync` (`N = 64` pinned H2D copies):
    - `4 KiB`: submit `103.9 -> 20.9 us` (**`4.96×`**), wall `117.2 -> 54.3 us` (**`2.16×` WIN**).
    - `32 KiB`: submit `86.1 -> 22.9 us` (**`3.76×`**), wall `258.9 -> 190.2 us` (**`1.36×` WIN**).
    - `256 KiB`: submit `99.3 -> 24.8 us` (**`4.00×`**), wall `2,982.9 -> 3,439.5 us` (**`0.87×` wire-bound!**).
    - `2,048 KiB`: submit `93.9 -> 32.3 us` (**`2.91×`**), wall `11,172.2 -> 10,079.7 us` (**`1.11×` wire-bound**).
  - Zero-copy exchange buffer rotation (`30 × 2 MiB` swaps): `D2H + memcpy` = `8.67 ms` vs `zero_copy_ptr_swap` = **`4.85 ms` (`-3.82 ms`, `1.79×` faster)**.
  - Copy-stream sparse events (`256 × 512 KiB`, Linux): `1/copy = 10.59 ms` vs `1/16-batch = 10.50 ms` (`0.9%` delta on Linux; major `-10..14%` win specifically on Windows WDDM).
- **Falsifier:** Zero-copy pointer rotation requires extra pinned spare buffers (`N_swaps × size_class`); on host-RAM-starved systems (`<= 16 GB` RAM with CMA/pinning limits), cap `N_swaps` per window rather than blowing pinned RAM limits.

## Pitfalls
- On Linux, `IOMMU DMA-FQ` translation cuts pinned PCIe H2D BW by `~30%` (`12.3 -> 7.7–9.2 GB/s`); verify `iommu=pt` when PCIe H2D falls far below link rate.
- When using `cudaHostRegisterMapped` with zero-copy pointer rotation, update the GPU device-pointer lookup table atomically on the compute stream before the next layer reads the swapped slot.
