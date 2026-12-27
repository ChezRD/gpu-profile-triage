# `vmm-elastic-kv-expert-trading-and-incremental-eviction`

- **Op:** `kv-cache`
- **Bottleneck:** `memory-capacity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Using CUDA Driver VMM (`cuMemAddressReserve` / `cuMemUnmap` / `cuMemMap` at `2 MiB` granularity) lets KV cache grow zero-copy (`61.8 us / 2 MiB`, **`0 B` copy, `0 B` peak dual-VRAM spike** vs `+768 MiB` peak spike for `cudaMalloc+copy+free`) by dynamically reclaiming tail handles from the coldest MoE experts; pairing with **incremental pinned eviction segments** (allocating `cudaMallocHost` only for newly evicted slabs) cuts eviction pause **`26.02×`** (`737.62 -> 28.35 ms`) on `sm_89` vs a full-model pinned mirror, while a per-size-class VRAM floor (`floor_n = n_layers`) prevents mixed-quant expert starvation.

## Mechanism & Math
1. **Why traditional `cudaMalloc`+copy+free KV growth hits an artificial OOM ceiling:**
   - Growing a contiguous KV buffer from `768 MiB -> 1,024 MiB` via `cudaMalloc + cudaMemcpy + cudaFree` must hold **both** the old and new buffers simultaneously (`+768 MiB` peak dual-residency overhead, or `1.2–1.8 GB` at 128K–256K context!), crashing `1–2 GB` short of physical VRAM on 12–16 GB consumer GPUs.
   - Worse, `cudaFree`+`cudaMalloc` changes the KV virtual address, invalidating every captured CUDA Graph that references the KV pointer!
2. **Zero-copy VMM VA-reservation + KV-vs-Expert physical handle trading:**
   - At startup, reserve two contiguous virtual address ranges via `cuMemAddressReserve` aligned to `cuMemGetAllocationGranularity` (`2 MiB` on `sm_89`): one for maximum context KV (`va_kv`) and one for the MoE expert pool (`va_exp`).
   - All physical VRAM is backed by `2 MiB` `CUmemGenericAllocationHandle` slabs. When KV needs to grow past the guard floor (`256 MiB` free), back up only the tail `2 MiB` chunks of the coldest experts (sorted hot/looped-core first, cold 1× layers last), call `cuMemUnmap(va_exp + off, 2MiB)`, and immediately `cuMemMap(va_kv + kv_end, 2MiB, 0, handle, 0)` + `cuMemSetAccess(...)`:
     - **`0 B` device-to-device copy**, **`0 B` dual-residency VRAM spike**, **stable `va_kv` pointer** (CUDA Graphs stay valid!), and `~62 us` per `2 MiB` chunk (`23.75 ms` for `768 MiB`).
   - When the long-context session finishes, unmap tail KV handles and remap them back into `va_exp` to restore full VRAM expert residency.
3. **Incremental pinned eviction segments (`evict_segs`) & per-size-class residency floor:**
   - **Never** allocate a full-model pinned host mirror (`cudaMallocHost(2..12 GiB)`) at eviction time — pinning `2 GiB` alone stalls the decode thread **`737.6 ms`** (and triggers host-pin OOM on 16–32 GB RAM machines). Allocate `cudaMallocHost` **incrementally** for only the newly evicted slab span (e.g., `64 MiB` -> `28.35 ms` including D2H, **`26.02×` faster**), and `cudaFreeHost` each segment as soon as `give()` remaps chunks back.
   - When MoE layers use mixed quantization with unequal expert byte sizes, hot/cold swaps require same-size pairs. Reserve a residency floor (`floor_n = n_layers` VRAM slots per size class) so no quantization class is ever evicted to 0 VRAM slots (where it could never be promoted again).

## Actionable Rule
1. On 8–24 GB consumer GPUs running long-context MoE inference (`>= 64K`), back both the KV cache and resident MoE expert pool with `2 MiB` CUDA VMM handles inside reserved VA ranges (`cuMemAddressReserve`) so KV grows zero-copy by trading physical handles with the coldest experts.
2. Back evicted VMM expert ranges using **incremental** pinned host segments (`evict_segs`, sized strictly to the newly unmapped span) — never allocate a full-model pinned mirror on demand.
3. Enforce a per-size-class VRAM residency floor (`floor_n >= n_layers`) whenever mixed-quant MoE experts have distinct slab sizes.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti 16 GB sm_89 @ 2535 MHz`, CUDA 13.5 Driver API `cuMem*`, `gran = 2,048 KiB`):**
  - Grow KV `256 MiB -> 1,024 MiB` (`384 × 2 MiB` chunks):
    - Traditional `cudaMalloc + cudaMemcpy + cudaFree` (`512 -> 768 -> 1024 MiB`): `22.29 ms`, **`+768 MiB` peak dual-VRAM spike**, VA changes every step.
    - VMM handle trading (`cuMemUnmap` expert tail -> `cuMemMap` KV): **`23.75 ms` (`61.8 us / 2 MiB`)**, **`0 B` D2D copy**, **`0 B` dual-VRAM spike**, **fixed `va_kv` VA**.
  - Host eviction staging pause:
    - Full-mirror `cudaMallocHost(2 GiB)`: **`737.62 ms`**.
    - Incremental `64 MiB` `cudaMallocHost` + D2H copy: **`28.35 ms` (`26.02×` faster!)**.
- **Falsifier:** On static short-context workloads (`<= 8K`) or models that fit 100% in VRAM with `> 4 GiB` headroom, fixed pre-allocated `cudaMalloc` buffers are simpler and have zero `cuMemMap` management overhead.

## Pitfalls
- Every `cuMemMap` MUST be followed by `cuMemSetAccess(..., CU_MEM_ACCESS_FLAGS_PROT_READWRITE)` before any kernel touches the newly mapped range, or the GPU immediately raises `CUDA_ERROR_ILLEGAL_ADDRESS`!
- Unmapping a VMM range that is still referenced by an in-flight async kernel causes immediate MMU page faults (`Xid 31`); synchronize the compute stream (or use a 4-stage async swap state machine with recorded events) before calling `cuMemUnmap`.
