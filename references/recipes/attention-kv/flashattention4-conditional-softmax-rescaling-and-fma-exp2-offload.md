# `flashattention4-conditional-softmax-rescaling-and-fma-exp2-offload`

- **Op:** `attention.prefill`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Under Blackwell's asymmetric scaling (`2×` Tensor Core throughput with flat `MUFU.EX2` SFU and SMEM bandwidth), online softmax becomes the primary stall; combining **warp-granularity conditional rescaling** (skip `O *= exp(m_old - m_new)` when `m_new - m_old <= τ`, cutting rescaling **`9.7×`** at `τ = 4.0` with **`0` accuracy loss**) with **degree-3 Cody-Waite polynomial `exp2` on the FMA pipe** removes SFU/vector bottlenecks and lifts prefill to `71%` MFU (`1.3×` over cuDNN).

## Mechanism & Math
1. **Why Blackwell attention flips from MMA-bound to SFU/rescale-bound:**
   - On `sm_100`/`sm_120`, asynchronous Tensor Core throughput (`tcgen05` / `2-CTA` MMA) scaled ~`2×` over Hopper while Special Function Unit throughput (`MUFU.EX2`), shared-memory bandwidth, and FP32 vector rescale bandwidth stayed largely flat.
   - Standard online softmax rescales the entire `D`-wide accumulator tile `O *= exp(m_old - m_new)` on every KV block where any single key exceeds the previous running maximum, burning both `MUFU.EX2` and vector `FMUL` cycles while stalling the MMA pipeline.
2. **Conditional softmax rescaling (`m_new - m_old <= τ`):**
   - Instead of rescaling on every tiny increase in the running maximum, test at warp granularity whether the maximum shift exceeds a safety threshold $\tau > 0$ (e.g., $\tau = 4.0$ to $8.0$ in natural-log units).
   - When $\max_{\text{row}}(m_{\text{cand}} - m_{\text{cur}}) \le \tau$, **keep $m_{\text{cur}}$ unchanged** and skip multiplying `O` and `l` entirely. The unshifted weights $\exp(s - m_{\text{cur}}) \le e^{\tau}$ (e.g., $e^4 \approx 54.6$, $e^8 \approx 2,981$) stay comfortably inside FP32 dynamic range with zero overflow risk, and exact normalization `O / l` cancels the constant factor mathematically.
3. **Software polynomial `exp2` offload + 5-stage warp specialization:**
   - Splitting `exp2` work between hardware `MUFU.EX2` and a **degree-3 Cody-Waite Horner polynomial** evaluated on abundant FMA units (`~1 ULP` in BF16, zero accuracy penalty) relieves the SFU queue.
   - Pairing this with a 5-stage warp-specialized pipeline (`Load -> MMA -> Softmax -> Correction -> Epilogue`) and `2-CTA` cooperative MMA keeps Tensor Memory (`TMEM`) fed continuously.

## Actionable Rule
1. **Add warp-uniform conditional softmax rescaling (`τ ∈ [4.0, 8.0]`) to online-softmax prefill/decode kernels** whenever NCU shows high FP32 vector/correction overhead or SFU stalls inside the KV loop; always guard `τ` so `exp(τ)` stays well below FP16/BF16 intermediate overflow if `P` is cast to 16-bit before `PV` MMA (for FP16 `P`, cap `τ <= 4.0..6.0` so `exp(τ) <= 403 << 65504`).
2. **Offload a fraction of `MUFU.EX2` to Cody-Waite degree-3 Horner FMA** when `xu_pipe` / `MUFU` utilization limits warp issue (50/50 split on `sm_89` yields `+46%` on `exp2`; essential on Blackwell `sm_100+`).
3. **Keep the threshold decision warp-uniform (`__any_sync` / warp-max)** so conditional rescaling never introduces intra-warp branch divergence.

## Verification & Falsifier
- **Evidence (live RTX 4060 Ti `sm_89 @ 2535 MHz` NCU + exact FP32/FP64 + published B200 silicon, `arXiv:2603.05451`):**
  - **Live `sm_89` NCU — BOTH sides of the SFU/rescale boundary (`256` tiles, `136 CTAs × 128t`, `0 B` stack):**
    - *Wide `O` tile (`32` accs/thread, SFU+rescale-heavy):* `tau = 0` (`100% MUFU.EX2`): `78.18 us` (`17.83M` insts) -> **`tau = 4.0` (`100% MUFU.EX2`): `68.51 us` (`+14.1%`, `-16.2%` insts)** -> **`tau = 4.0 + 50/50 Cody-Waite FMA`: `65.09 us` (`+20.1%` vs baseline, `+5.3%` over `tau = 4.0` alone)** even though total insts rise back to `17.86M`.
    - *Narrow `O` tile (`8` accs/thread, `5× SHFL` + score ALU unsaturated on `xu_pipe`, `relL2(tau4) = 1.79e-7`, `relL2(fma50) = 1.58e-6`):* `tau = 4.0` cuts rescales **`38.7×`** (`116 -> 3`), **but** adding `50/50 Cody-Waite FMA` **regresses `-15.9%`** (`66.82 -> 76.90 us`, `+17.4%` insts) because `MUFU` was not saturated (`math_pipe_throttle = 5.0%`).
  - **Exact FP32 vs. FP64 online-softmax sweep (`L = 16,384`, `Bc = 64`, `256` tiles):** `τ = 0.0` `107/255` rescales (`rel_L2 = 4.20e-07`) -> **`τ = 4.0` `11/255` (`9.7×` fewer, `rel_L2 = 3.60e-07`)** -> `τ = 8.0` `1/255` (`rel_L2 = 3.89e-07`).
  - **Blackwell B200 BF16 silicon:** Up to **`1,613 TFLOPs/s` (`71%` MFU)** forward pass, **`1.3×` over cuDNN 9.13** and **`2.7×` over baseline Triton**, with `~10×` fewer output rescaling steps.
- **Falsifier:** Log rescale trigger rate (`rescales / tiles`), `xu_pipe` active %, and max `P` magnitude before FP16/BF16 cast. Gate `Cody-Waite FMA` offload strictly on proven `xu_pipe` saturation (otherwise `+7..8` extra FMA/ALU insts per `exp2` regress latency `-15%` as shown on `sm_89`), and reject `τ` if `exp(τ)` risks saturating the `P`-operand precision (`FP16` max `65,504`, `FP8 E4M3` max `448` -> cap `τ <= 4.0` for FP8 `P`).

## Pitfalls
- Setting `τ = 8.0` (`e^8 ≈ 2,981`) when `P` is quantized to FP8 `E4M3` (max `448`) or `uint8` (`255`) causes immediate overflow/clipping — bound `τ` strictly to the `P`-operand range, not just FP32 `O`!
- Evaluating the rescale branch per-thread instead of warp-uniformly causes lockstep execution of both paths and erases the speedup.
