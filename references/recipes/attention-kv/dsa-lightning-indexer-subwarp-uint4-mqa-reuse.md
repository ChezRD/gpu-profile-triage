# `dsa-lightning-indexer-subwarp-uint4-mqa-reuse`

- **Op:** `attention.sparse`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Replacing 32-lane 1-word `dp4a` (`0.2 dp4a/SHFL`) with 4-lane `uint4` sub-warps (`4..8 dp4a / 2 SHFL.XOR`) and hoisting MQA `k_idx` loads once across all `H_I` indexer heads accelerates DeepSeek Sparse Attention (DSA) Lightning Indexer `26.0x` on `sm_89` (`0.13 -> 3.38 TOPS`, `60 -> 48` regs, `66.7% -> 83.3%` occ, `1.0x` coalesced UA, `0` BC, `0` Top-K index mismatches).

## Mechanism & Measured Silicon Proof (`sm_89 @ 2535 MHz`)

DeepSeek Sparse Attention (DSA) computes an MQA-shared Lightning Indexer score $I_{t,s} = \sum_{h=0}^{H_I-1} w_{t,h} \cdot \mathrm{ReLU}(\langle q_{t,h}, k_s \rangle)$ across all cached positions $s \in [0, S)$, followed by exact Top-$K$ selection (`active_tok_ids[t, 0..K-1]`) feeding a register-resident sparse attention pass (`0 B` SMEM tile).

A naive 32-lane-per-token `int32` implementation suffers three simultaneous walls:
1. **Strided scalar scale loads (`ks[s]`):** 32 lanes reading non-contiguous positions trigger `8.0x` global sector over-fetch (`FAIAL_COST_UA_UNCOALESCED`).
2. **Shuffle-dominated inner loop (`0.2 dp4a/SHFL`):** loading one `int32` word per lane and running a 5-stage warp XOR reduction (`5x SHFL.BFLY`) per `dp4a` stalls `LSU/MIO` at `0.13 TOPS`.
3. **Repeated MQA key reads:** reloading `k_idx[s]` inside the `h = 0..H_I-1` loop multiplies key memory traffic by $H_I$.

Mapping **8 sub-warps of 4 lanes per warp** (`lane4 = lane & 3`, one sequence position $s$ per 4-lane group) resolves all three walls simultaneously:
- Each 4-lane group loads 64 B (`4 x uint4 = 64 int8` = `D=64`, or `2 x uint4` per lane for `D=128`) of `k_idx[s]` **once into registers**, achieving exact `1.0x` coalesced sectors (`LDG.128`).
- The hoisted `kv0`/`kv1` registers are reused across all $H_I$ query heads (`4..8x IDP.4A` per `2x SHFL.XOR` = `2.0..4.0 dp4a/SHFL`).
- Exact deterministic Top-$K$ selection runs per token in `O(1)` SMEM (`s_val[kWarps]`, `s_idx[kWarps]`, `256 B` total) with tie-breaking on lowest `s` (`0` index mismatches vs CPU FP64 reference).

| Implementation (`T=128, H_I=32, S=2048, D=128, TopK=32`) | Regs / Occ | Global UA Over-Fetch | Measured Throughput | Speedup |
|---|---:|---:|---:|---:|
| 32-lane 1-word `dp4a` + per-head `k_idx` reload | `60r` / `66.7%` | `8.0x` | `0.13 TOPS` | `1.0x` |
| **4-lane `uint4` sub-warp + MQA `k_idx` reg hoist** | **`48r` / `83.3%`** | **`1.0x`** | **`3.38 TOPS`** | **`26.0x`** |

## Actionable Rule
1. **Map MQA sparse indexers to 4-lane `uint4` sub-warps:** Assign one candidate token $s$ per 4-lane group so `D=64` fits in one `uint4` per lane (`D=128` in two `uint4`), and hoist `k_idx[s]` reads outside the `h = 0..H_I-1` query-head loop.
2. **Keep sub-warp shuffles at width 4 (`xor 1, xor 2`) with uniform `0xFFFFFFFFu` mask:** Avoid lane-varying subgroup masks (which trigger `ptxas 13+` `WARPSYNC` trampoline spills) and cut shuffle overhead from 5 stages to 2.
3. **Pair with register-resident sparse decode (`dsa_sparse_attn`):** Keep the Top-$K$ sparse attention accumulator in registers (`0 B` SMEM tile, `dp4a` over planar `Q8` KV) and select the optimal thread/register variant per platform via `bundle-autotune`.

## Verification & Falsifier
- Verify with `gpu_diag.py codegen --op attn_verify --quant dsa_indexer --sm sm_89` (`ptxas`: `0 B` stack, `<= 48` regs; `faial --mode all --strict-cost`: `DRF=PASS, BC=0, UA=PASS`).
- Falsifier: Any `UA > 1.25x` on `k_idx`/`ks` or `regs > 64` indicates broken `uint4` alignment or unhoisted MQA key reloads; live parity must assert `idx_mis == 0` against CPU FP64 tie-broken sorting plus `4/4 compute-sanitizer` clean.

## Related Recipes
- [bmma-1bit-coarse-kv-prefilter](bmma-1bit-coarse-kv-prefilter.md)
- [ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap](../cuda-microarch/ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap.md)
- [direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification](direct-quantized-q-zero-smem-stage-and-gqa-rcap-read-amplification.md)
