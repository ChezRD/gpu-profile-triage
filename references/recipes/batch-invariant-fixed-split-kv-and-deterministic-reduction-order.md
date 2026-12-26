# `batch-invariant-fixed-split-kv-and-deterministic-reduction-order`

- **Op:** `attention.decode`
- **Bottleneck:** `numerical-drift`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Even at `temperature = 0`, greedy decoding diverges under dynamic batching because adaptive Split-KV attention and adaptive `Split-K` GEMMs alter the floating-point reduction tree whenever batch size changes (`97.7%–98.4%` of FP32 outputs shift by up to `857 ULP`); switching Split-KV from variable `num_splits` to a **constant `split_size`** (`0/128` bit diffs, `0 ULP`) plus batch-invariant `RMSNorm` and fixed GEMM tiling guarantees 100% bitwise determinism across batch sizes.

## Mechanism & Math
1. **Why `temperature = 0` is nondeterministic under dynamic batching:**
   - Standard Split-KV decode heuristics pick `num_splits` dynamically from `sm_count / (batch_size * n_kv_heads)` to keep SMs busy: at `B = 1` a sequence of `8,192` tokens runs `16` splits (`512` keys/split), while at `B = 16` the exact same sequence runs `1` split (`8,192` keys/split).
   - Because IEEE-754 floating-point addition and online-softmax rescaling are non-associative, changing split boundaries alters both the per-split local max $m_s$ and the Stage-2 merge order — producing ULP-level differences on nearly every output channel that cascade across transformer layers into greedy token flips.
   - The same non-associativity occurs when GEMM switches `Split-K` factors or tile schedules by batch size $M$, or when `RMSNorm` changes warp/CTA reduction trees.
2. **Achieving strict batch invariance:**
   - **Fixed `split_size` attention:** Partition the KV sequence by a **constant chunk length** (`split_size = const`, e.g., `256` or `512` tokens) so `num_splits = ceil(L / split_size)` depends **solely on sequence length $L$**, never on concurrent `batch_size`.
   - **Batch-invariant GEMM & `RMSNorm`:** Keep a single fixed `K`-reduction order (disable batch-dependent `Split-K` switching in deterministic mode) and fixed per-row warp reduction in `RMSNorm`.
3. **Throughput trade-off:**
   - Pinning `split_size` and disabling dynamic `Split-K` forfeits peak occupancy tuning at extreme batch sizes (small tax on decode throughput), so batch-invariant mode is an explicit opt-in for reproducible benchmarks, regression gates, and on-policy RL rollouts.

## Actionable Rule
1. **Provide a `--batch-invariant` / deterministic execution mode** for evals, CI parity gates, and RL rollouts that enforces: (a) constant KV `split_size` (never batch-dependent `num_splits`), (b) fixed `RMSNorm` reduction tree, and (c) fixed GEMM `K`-reduction schedule.
2. **Verify determinism across varying concurrent batch sizes (`B ∈ {1, 2, 4, 8, 16}`):** Assert 100% byte-identical logit hashes for the same prompt regardless of co-scheduled neighbor requests.
3. **Keep adaptive Split-KV / `Split-K` enabled in latency-first serving** when bitwise batch invariance is not required, and never mix runs from different batch sizes in a greedy-hash A/B test without enabling deterministic mode.

## Verification & Falsifier
- **Evidence (live RTX 4060 Ti `sm_89 @ 2535 MHz` GPU + NCU + exact IEEE-754 verification, `L = 8,192`, `D = 128`):**
  - **Live `sm_89` CUDA Split-KV (`B = 1` vs `B = 8`, `H = 1`, `L = 8,192`, `0 B` stack):**
    - `Adaptive num_splits` (`16` splits at `B = 1` vs `2` splits at `B = 8`): **`123 / 128` (`96.1%`) GPU FP32 outputs differed, `max_ULP = 602`**.
    - **`Fixed split_size = 512` (`16` splits at both `B = 1` and `B = 8`):** **`0 / 128` (`0.0%`) differed, `max_ULP = 0`** (100% bitwise identical on GPU).
    - **Measured NCU merge tax (`sm_89`, `34 SMs`):** Stage-2 merge across `16` splits costs **`6.3 us`** (`2.0%` of the `307.8 us` Stage-1 scan at `95.4%` DRAM); at moderate `B = 8, H = 1`, fixed `split_size = 512` (`128` CTAs, `314.1 us`) actually beats under-saturated `2`-split (`16` CTAs, `1,014.5 us`, `30.1%` DRAM) by **`3.23×`**, with the merge tax only appearing at very high concurrency (`B * H_kv >= 2 * N_SM`) where `num_splits = 1` already saturates SMs without Stage-2 merge.
  - **CPU IEEE-754 cross-check (`L = 8,192`):** `1` vs `16` splits `125/128` (`max_ULP = 647`); `4` vs `16` splits `126/128` (`max_ULP = 857`); fixed `512` `0/128` (`0 ULP`).
- **Falsifier:** Run the same prompt alone (`B = 1`) and padded/co-batched (`B = 8`, `B = 16`) at `temperature = 0`; any logit hash mismatch proves a batch-dependent reduction tree remains in attention, GEMM, or norm. Measure the tok/s delta between adaptive and batch-invariant modes to bound the determinism tax.

## Pitfalls
- Assuming `cudaStreamSynchronize` or deterministic RNG seeds (`seed = 42`) make greedy serving deterministic — dynamic batching still mutates reduction trees inside Split-KV and GEMM.
- Fixing `num_splits` as a function of `sm_count` still breaks cross-GPU reproducibility if evaluated across cards with different SM counts; `split_size = const` is hardware-count invariant as well.
