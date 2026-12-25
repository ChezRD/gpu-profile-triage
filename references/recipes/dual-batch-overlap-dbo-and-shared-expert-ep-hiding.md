# `dual-batch-overlap-dbo-and-shared-expert-ep-hiding`

- **Op:** `multi-gpu.collective`
- **Bottleneck:** `interconnect-latency`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Under Expert Parallelism (`EP`) on multi-GPU MoE serving, synchronous `AllToAll` dispatch/combine leaves Tensor Cores idle for `25–50%` of each layer; splitting the microbatch into two independent halves (`A`/`B`, **Dual-Batch Overlap / DBO**) so half `A`'s `AllToAll` runs concurrently with half `B`'s Attention/MoE GEMM — plus executing the dense **shared expert** during `AllToAll` combine — hides up to `~100%` of communication latency whenever each half-batch stays above the GEMM Tensor Core ridge point.

## Mechanism & Math
1. **Serial EP bottleneck vs. Dual-Batch Overlap (DBO / TBO) schedule:**
   - In a standard MoE layer with Expert Parallelism, the GPU runs `Attention -> Router -> AllToAll Dispatch (stall) -> Routed MoE GEMM -> AllToAll Combine (stall)`. Total step time is serial: $T_{\text{serial}} = T_{\text{comp}}(B) + T_{\text{comm}}(B)$.
   - **DBO** splits batch $B$ into two micro-batches $A, B'$ of size $B/2$ running on staggered streams/SM partitions: while $A$ executes `AllToAll` dispatch/combine over NVLink/RDMA/PCIe, $B'$ executes Attention or Routed MoE GEMMs. Ideal step time drops to:
     $$T_{\text{DBO}} \approx 2 \cdot \max\bigl(T_{\text{comp}}(B/2),\; T_{\text{comm}}(B/2)\bigr)$$
     delivering up to **`1.3–1.8×`** throughput when $T_{\text{comp}} \approx T_{\text{comm}}$.
2. **Shared-expert communication overlap (works even at low batch size):**
   - Modern MoEs (e.g., DeepSeek-style architectures) pair routed experts with `1–2` always-active dense **shared experts** whose inputs are already local to every GPU (zero `AllToAll` dependency).
   - Launching the dense shared-expert FFN on a concurrent stream immediately after issuing the routed `AllToAll` dispatch/combine hides communication behind local compute **without halving batch size** — avoiding DBO's low-batch GEMM underutilization penalty.
3. **The low-batch DBO cliff (`ANTI` when $B/2 < M_{\text{ridge}}$):**
   - Halving $B \to B/2$ halves tokens-per-expert in grouped MoE GEMMs. When $B/2$ drops below the Tensor Core arithmetic-intensity ridge point (so GEMM becomes weight-bandwidth-bound), $2 \cdot T_{\text{comp}}(B/2) \approx 2 \cdot T_{\text{comp}}(B)$ — **doubling weight-read traffic** and making DBO *slower* than serial execution!

## Actionable Rule
1. **Always enable Shared-Expert overlap with `AllToAll` first:** It requires zero batch splitting and strictly reduces critical-path latency whenever `T_shared_expert` and `T_alltoall` can run on concurrent streams/SMs.
2. **Gate Dual-Batch Overlap (DBO) strictly on a minimum token threshold $B \ge B_{\min}$:** Only activate DBO in prefill or high-concurrency decode where each half-batch ($B/2$ tokens, i.e., `tokens_per_expert = (B/2) * k / E_local`) remains compute-bound above the GEMM tile ridge point (typically `>= 32–64` tokens/expert) AND communication accounts for `>= 20%` of layer time in `nsys`.
3. **Reserve explicit SM / stream priority budgets** (e.g., dedicated SMs or copy engines for async `AllToAll` kernels) so compute-heavy GEMMs do not starve communication kernel launch/progress.

## Verification & Falsifier
- **Evidence (analytical roofline + production MoE EP serving schedules):**
  - When $T_{\text{comm}} / T_{\text{layer}} = 0.40$ and $B/2$ stays compute-bound ($T_{\text{comp}}(B/2) = 0.5 T_{\text{comp}}(B)$), $T_{\text{DBO}} = 2 \cdot \max(0.30, 0.20) = 0.60 \cdot T_{\text{serial}}$ (**`1.67×`** speedup).
  - Conversely, at bandwidth-bound low batch ($B=8 \to B/2=4$, where $T_{\text{comp}}(B/2) \approx T_{\text{comp}}(B)$ because all expert weights are read twice), $T_{\text{DBO}} \ge 2 \cdot T_{\text{comp}}(B) > T_{\text{serial}}$ (**net slowdown up to `1.5–2×`**).
- **Falsifier:** Capture an `nsys` timeline comparing serial EP, Shared-Expert overlap, and DBO across `B ∈ {8, 32, 128, 512, 2048}`. Keep DBO enabled strictly above the empirically measured crossover `B_min` where `T_DBO(B) < 0.95 * T_serial(B)`.

## Pitfalls
- Enabling DBO unconditionally for low-batch interactive decode (`B = 1..16`) reads MoE weights twice per step (once per half-batch) and regresses latency dramatically.
- Launching `AllToAll` and compute on the same CUDA stream (or without asynchronous non-blocking collectives / sufficient SM headroom) serializes execution silently and shows zero overlap in `nsys`.
