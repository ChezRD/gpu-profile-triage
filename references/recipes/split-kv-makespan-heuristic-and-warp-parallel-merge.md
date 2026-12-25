# `split-kv-makespan-heuristic-and-warp-parallel-merge`

- **Op:** `attention.decode`
- **Bottleneck:** `occupancy`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Sizing Split-KV via integer makespan $\lceil B H_{kv} S / \text{SMs}\rceil (\lceil P_{\max}/S\rceil + 8)$ with a 20% combine gate prevents counterproductive splitting at `waves ~ 0.9`, while spreading Stage-2 split reduction across warps with coalesced SoA `part_ml` stores cuts `+0.5 us/split` merge latency—and prices tiny `8 B/row` `part_ml` sector flags (`<0.04%` bytes) before pointless refactors.

## Mechanism & Math
Two-stage Split-KV decode (`Stage 1 -> (part_o, part_ml)` + `Stage 2 -> out`) suffers from three recurring defects:
1. **Naive `waves < 1.0` Split Rule**: Splitting $S$ times divides loop pages $\lceil P_{\max}/S\rceil$ while multiplying CTAs $B H_{kv} S$. Whenever $B H_{kv} \in (0.5 \cdot \text{SMs}, \text{SMs})$ (e.g., `B=4, H_kv=8 -> 32 CTAs` on `34 SMs`, `waves = 0.94`), `S=2` jumps `rounds` from `1 -> 2` while halving pages, leaving makespan flat while paying `+8` pipeline-prologue blocks + `Stage 2` launch! Model makespan explicitly:
 $$\text{cost}(S) = \left\lceil \frac{B H_{kv} S}{\text{SMs}} \right\rceil \left(\left\lceil \frac{P_{\max}}{S} \right\rceil + P_{\text{prologue}}\right), \quad P_{\text{prologue}} \approx 8$$
 and enable $S > 1$ **only** if $6 \cdot \text{cost}(S) < 5 \cdot \text{cost}(1)$ and $P_{\max} \ge 2 S$ (computing $P_{\max}$ from the batch's actual max pages, **never** global KV pool capacity).
2. **Serial Stage-2 Merge Bottleneck**: A naive Stage-2 kernel assigns 1 thread per head dim `d` and loops serially over all `splits` behind dependent `block_table -> sink` chains (`+0.5 us/split` at `B=1`, erasing Stage-1 gains). Spreading splits round-robin across `nw` warps (each lane `l` loading coalesced `lane + 32*c` from `part_o`, computing a warp-local `(m_w, sum_l, sum_o)` and combining in SMEM) parallelizes the merge across splits.
3. **`part_ml` `8 B/row` Uncoalesced Store Triage Rule**: When Stage 1 writes `part_o` (`32/32` coalesced `D=128`) and an `8 B` `(m, l)` metadata pair per `(split, head)`, non-contiguous `[head][split]` layout triggers `ncu` `13.1/32` sector warnings (`STG.E.64` strided). **Fix cheaply** by storing `part_m[split, head]` and `part_l[split, head]` in SoA contiguous order (`STG.E.32` coalesced across warp lanes), **or verify Amdahl byte share first**: `24 B` wasted sector padding per split vs `64–256 KB` KV read is `<0.04%` of kernel traffic (~1–3 us max), so never spend a kernel rewrite on `part_ml` alone unless `part_ml` sits inside a multi-token verify loop with high `splits`.

## Actionable Rule
Implement `split_k_heuristic` with `P_prologue=8`, `min_pages_per_split=2`, `6/5` overhead gate, and batch-tight `P_max`; use warp-parallel Stage-2 split reduction with coalesced `lane + 32*c` loads; lay out `part_m`/`part_l` in SoA `[split][head]` rather than AoS `[head][split]` when `G >= 4` or `M >= 4` rows are active per CTA.

## Verification & Falsifier
- Empirical probe: proved `B=4, H_kv=8` (`waves=0.94`) MUST choose `splits=1` (`520 < 528`), whereas `B=1, H_kv=8` (`waves=0.24`) wins at `splits=4` (`520 -> 136`, `1 wave`) and regresses at `splits=8` (`144`, `2 waves`).
- Empirical probe: verified `[head][split]` emits `STG.E.64` while SoA `[split][head]` emits unit-stride `STG.E` across lanes.
- Confirmed on integer makespan Split-KV schedulers and warp-parallel Stage-2 merge kernels.

## Pitfalls
- Passing global `max_kv_capacity` instead of batch `max_pages_per_row` causes short requests to over-split into empty/prologue-dominated CTAs.
