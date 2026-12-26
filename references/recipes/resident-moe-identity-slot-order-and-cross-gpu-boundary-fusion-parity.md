# `resident-moe-identity-slot-order-and-cross-gpu-boundary-fusion-parity`

- **Op:** `correctness.parity`
- **Bottleneck:** `numerical-drift`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Two silent numerical/correctness bugs break multi-GPU and 100%-resident MoE engines despite passing unit smoke tests: (1) permuting VRAM expert slots by hot-profile frequency when `n_res == n_expert` destroys identity-indexed resident fast paths (`KL = 5.399`), and (2) fusing `add2 + rmsnorm` in FP32 registers inside interior layers while splitting `add2 -> BF16/FP16 store -> rmsnorm` at GPU stage boundaries mutates `22.3%` of elements by `1–2 ULP`, breaking 1-GPU vs. $N$-GPU greedy hashes.

## Mechanism & Math
1. **Resident MoE identity slot-order corruption (`slot != expert_id`):**
   - Offload planners sort experts by descending profile frequency so the hottest `n_res < n_expert` experts occupy VRAM slots `0 .. n_res-1`.
   - When an engine scales up to `100%` VRAM residency (`n_res == n_expert`, e.g., on 3–4 GPUs or smaller quant packs), fast paths frequently assume direct identity indexing (`slot == expert_id`) to skip indirection tables. Applying frequency permutation when `n_res == n_expert` silently routes tokens to the wrong expert weights — collapsing output quality (`KL = 5.399`, `top-1 = 11.5%`, runaway unclosed reasoning loops `4.48×` longer).
2. **Cross-GPU stage boundary `add2 + rmsnorm` rounding asymmetry:**
   - Inside a single GPU, fused `add2 + rmsnorm` holds the residual sum `s = fp32(x) + fp32(r)` at full `24`-bit FP32 mantissa precision before computing `rsqrt(mean(s^2) + eps)` and normalizing.
   - At a pipeline stage boundary between GPU $k$ and GPU $k+1$, the sender must materialize `mid = bf16/fp16(fp32(x) + fp32(r))` to global/P2P memory (`7`-bit BF16 or `10`-bit FP16 mantissa), and the receiver runs `rmsnorm` on the rounded `mid`.
   - That single extra rounding step shifts both `s` and the RMS denominator `inv_rms`, flipping `~22.3%` of normalized output elements by `1–2 ULP` — enough to diverge autoregressive greedy token hashes between 1-GPU and 4-GPU runs.

## Actionable Rule
1. **Guard every expert-slot permutation with strict partial-residency check:** Enforce `if (n_res < n_expert)` before sorting or remapping VRAM expert slots, and assert `slot_of_expert[e] == e` for all `e` whenever `n_res == n_expert` in an offline model-free unit test.
2. **Enforce symmetric boundary arithmetic in parity/repeatable modes:** Under `--repeatable` / `--lane-parity` (and during cross-GPU regression bisecting), disable cross-layer `add2 + rmsnorm` fusion — or materialize the exact same intermediate precision at every layer boundary — so 1-GPU and $N$-GPU pipeline runs produce byte-identical greedy hashes.
3. **Gate multi-GPU refactors on full-sequence logit KL + greedy hash parity, not single-layer cosine:** `1–2 ULP` drift passes `cosine > 0.99999` per layer yet diverges greedy tokens after 20–150 steps.

## Verification & Falsifier
- **Evidence:**
  - **Identity slot order (`n_res == n_expert` on 3–4 GPUs):** Frequency-permuted resident slots collapsed quality to `KL = 5.399`, `top-1 = 11.5%`, and `4.48×` unclosed thinking length vs. FP8 reference; guarding with `if (n_res < n_expert)` restored `KL = 0.1229`, `100.0%` (`149/149`) confident (`p >= 0.9`) top-1 agreement, and `1.06×` cleanly closed thinking.
  - **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`) GPU 32-layer `BF16` chain + NCU cost (`32 × 4,096 = 131,072` elems):**
    - Single boundary split (`add2 -> BF16 -> rmsnorm` vs fused FP32-sum): **`30,723 / 131,072` (`23.44%`)** GPU BF16 elements differed; after a 32-layer chain with 4 pipeline stage boundaries (`L = 0, 8, 16, 24`), **`24,712 / 131,072` (`18.85%`)** elements remained shifted.
    - **Measured NCU cost of disabling fusion in `--repeatable` mode:** fused `13.02 us` vs split `7.26 + 10.62 = 17.89 us` (**`+4.86 us` per boundary** -> `~19.4 us` across 4 stage boundaries, or `~155 us` across 32 layers).
  - **Exact IEEE-754 verification (`2,048 × 4,096 = 8,388,608` elements, `x ~ N(0,1)`, `r ~ N(0, 0.25^2)`, `w ~ 1 + 0.1 N(0,1)`):**
    - `BF16`: **`22.28%`** differing elements (`p99 = 1 ULP, max = 2 ULP`); `FP16`: **`22.30%`** differing elements (`max = 2 ULP`).
  - **Live multi-GPU parity:** Disabling cross-layer boundary norm fusion under `--repeatable` eliminated 1-GPU vs. 4-GPU greedy hash drift (`710abbff` -> exact match `ee05493bd54bf1c4` across 1 GPU and 4 GPUs).
- **Falsifier:** Run a model-free unit test asserting `slot == expert_id` when `n_res == n_expert`, and compare 1-GPU vs. $N$-GPU greedy token hashes over `>= 256` tokens under `--repeatable`; any hash mismatch or `KL > 0.05` on resident placement fails the release gate.

## Pitfalls
- Checking only `cosine >= 0.9999` on layer 0 hides both 1-ULP boundary drift (which compounds across 40+ layers) and slot-order bugs that only trigger when `n_res` reaches `n_expert` on multi-GPU configs.
- Assuming "100% resident is a trivial special case of partial offload" is false whenever fast-path kernels skip slot indirection.
