# `speculative-tree-tile-cliff-and-marginal-survival-stop`

- **Op:** `decode.speculative-draft`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Widening speculative verification past a GEMM tile or occupancy cliff (e.g., `M=16 -> 24`, `+29.2%` round time vs `+14.4%` acceptance) regresses wall-clock (`99.2 -> 87.8 tok/s`); stopping tree expansion via calibrated path survival $\hat{p}_{\text{path}} < \theta^*$ prevents sub-break-even nodes across all batch sizes.

## Mechanism & Math
Adding speculative draft nodes $M \to M + \Delta M$ increases expected accepted tokens $\mathbb{E}[A(M)]$, but verification latency $T_{\text{rnd}}(M)$ is piecewise non-linear:
$$T_{\text{rnd}}(M) = a + b \cdot M + \Delta_{\text{tile}}(M) + \Delta_{\text{MoE}}(M)$$
When $M$ crosses a hardware tile height (`BM16 -> 2 tiles` at `M=24`), register/SMEM occupancy cliff (`MT=3` / `WY24`), or MoE active-expert union knee, $\Delta_{\text{tile}}(M)$ causes a step jump in $T_{\text{rnd}}$. Net throughput $\text{TPS}(M) = \mathbb{E}[A(M)] / T_{\text{rnd}}(M)$ improves **if and only if**:
$$\frac{\mathbb{E}[A(M + \Delta M)]}{\mathbb{E}[A(M)]} > \frac{T_{\text{rnd}}(M + \Delta M)}{T_{\text{rnd}}(M)}$$
For a best-first draft tree, each candidate node $u$ with calibrated path survival $\hat{p}_{\text{path}}(u) = \prod_{e \in \text{path}(u)} \sigma(a \cdot \text{logit}(q_e) + b)$ contributes marginal expected accepted tokens $\hat{p}_{\text{path}}(u)$ at marginal verification price $\Delta T_{\text{node}}(B, M)$. Stopping expansion whenever $\max_u \hat{p}_{\text{path}}(u) < \theta^*(B, M) = \Delta T_{\text{node}} / \text{TPOT}_{\text{cur}}$ automatically prunes sub-break-even tail nodes and collapses trees back toward short chains as batch size $B$ saturates compute.

## Actionable Rule
1. Profile target verification step latency $T(B, M)$ across discrete $M \in \{1, 4, 8, 12, 16, 20, 24, 32\}$ to locate tile-quantization and occupancy cliffs before fixing draft block/tree sizes.
2. Never ship a static `M > 16` verification width unless $\mathbb{E}[A(M)] / \mathbb{E}[A(16)]$ exceeds $T_{\text{rnd}}(M) / T_{\text{rnd}}(16)$ across short, mid, and long contexts.
3. Implement best-first tree expansion using a 2-parameter Platt-calibrated survival score $\hat{p}(e) = \sigma(a \cdot \text{logit}(q_e) + b)$ (fit on logged verification outcomes) with load-dependent stopping threshold $\theta^*(B)$.

## Verification & Falsifier
- **Probe:** Calibrating to `M=16` (`3.97 tok/rnd`, `40.02 ms`, `99.2 tok/s`) vs `M=24` (`4.54 tok/rnd`, `51.71 ms`, `87.8 tok/s`): round cost jumps **`+29.2%`** for **`+14.4%`** acceptance, requiring $5.13\text{ tok/rnd}$ to break even (deficit `-0.59`). Marginal node survival $\bar{s} = 0.071 < \theta^* = 0.145$, so calibrated stopping prunes before `M=24`.
- **Falsifier:** Any speculative width increase where $\Delta T_{\text{rnd}} / T_{\text{rnd}} \ge \Delta \mathbb{E}[A] / \mathbb{E}[A]$ must be rejected regardless of higher $\mathbb{E}[A]$.

## Pitfalls
- Evaluating speculative configs solely by Mean Accepted Tokens (`MAT` / $\tau$) without dividing by measured `T_rnd(B, M)` under real target tile shapes.
- Storing per-node proposal distributions during sampling tree expansion wastes memory and bandwidth; recompute sibling residual probabilities on demand only along the $\sim \tau$ visited verification nodes.
