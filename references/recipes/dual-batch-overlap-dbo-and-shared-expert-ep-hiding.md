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
- **Evidence (quiet-box RTX 4060 Ti `sm_89 @ 2535 MHz` cuBLAS BF16 + async PCIe AllToAll proxy + isolated NCU ridge sweep):**
  - **Isolated NCU `cuBLAS BF16 (4096 × 4096 × B)` ridge-point curve (`32 MiB` routed weight):**
    - Bandwidth-bound flat floor: `B = 2..16`: **`127.8–131.6 us` (`DRAM = 94.7–95.0%`)**, `B = 32`: `147.2 us` (`96.0%`), `B = 64`: `154.6 us` (`95.6%`).
    - Ridge transition & compute-bound scaling: `B = 128`: `134.3 us` (`TC = 36.4%`, `128×128` tile) -> `B = 256`: **`217.6 us` (`DRAM = 58.9%, TC = 44.9%`)** -> `B = 512`: **`422.1 us` (`DRAM = 39.2%, TC = 46.2%`, `2 × T(256) ≈ T(512)`)**.
  - **Live quiet-GPU schedule sweep (`W_routed = 32 MiB`, `W_shared = 16 MiB`, async D2H+H2D copy stream):**
    - **`B = 8`:** `serial = 0.243 ms` | **`shared_ovlp = 0.203 ms` (`1.20×` WIN)** | **`dbo = 0.392 ms` (`0.62×`, `-38%` regression from `2×` weight reads!)**.
    - **`B = 16`:** `serial = 0.256 ms` | **`shared_ovlp = 0.214 ms` (`1.20×` WIN)** | **`dbo = 0.427 ms` (`0.60×`, `-40%` regression!)**.
    - **`B = 32`:** `serial = 0.365 ms` | **`shared_ovlp = 0.203 ms` (`1.79×` WIN)** | **`dbo = 0.433 ms` (`0.84×`, `-16%` regression)**.
    - **`B = 64`:** `serial = 0.409 ms` | **`shared_ovlp = 0.231 ms` (`1.77×`)** | `dbo = 0.403 ms` (`1.01×` break-even vs serial).
    - **`B = 128`:** `serial = 0.548 ms` | `shared_ovlp = 0.349 ms` (`1.57×`) | `dbo = 0.444 ms` (`1.23×`).
    - **`B = 256 / 512`:** `serial = 1.029 / 1.964 ms` | `shared_ovlp = 0.669 / 1.325 ms` (`1.54× / 1.48×`) | **`dbo = 0.688 / 1.325 ms` (`1.49× / 1.48×`)** once `B/2` crosses the `128–256` TC ridge point.
- **Falsifier:** Capture an `nsys` timeline comparing serial EP, Shared-Expert overlap, and DBO across `B ∈ {8, 32, 64, 128, 256, 512}`. Always enable Shared-Expert overlap first, and keep DBO gated strictly above the empirically measured crossover `B_min` where `B/2` stays compute-bound (`T_DBO(B) < 0.95 * T_shared_ovlp(B)`).

## Pitfalls
- Enabling DBO unconditionally for low-batch interactive decode (`B = 1..16`) reads MoE weights twice per step (once per half-batch) and regresses latency dramatically.
- Launching `AllToAll` and compute on the same CUDA stream (or without asynchronous non-blocking collectives / sufficient SM headroom) serializes execution silently and shows zero overlap in `nsys`.
