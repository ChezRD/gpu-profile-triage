---
id: mlx-split-submit-speculative-verify
op: e2e.pipeline
technique: periodic-async-command-buffer-split-submit
bottleneck: launch-overhead
hardware: Apple Silicon unified-memory GPU (80-core, 96 GB)
regime: single-batch (B=1) speculative draft -> exact verify (48 layers, L=3 rows) under lazy graph construction at 1K-100K context
verdict: WIN
effect: Asynchronously submitting the running hidden state every N=4 layer visits during lazy verify-graph construction eliminates GPU idle behind the draft, cutting 1K cycle time 18.70->17.30 ms (matching the 1.31 ms reorder-oracle ceiling), lifting TPOT +7.56% (1K) / +5.75% (100K), and reducing suite runtime 351.90->332.59 s (-5.49%) bit-identically
model-scope: any multi-layer autoregressive/speculative decoder built on a lazy command-queue runtime
preconditions: forward pass is built lazily with split points outside compiled monolithic regions; a preceding GPU job (e.g. draft) is already in flight when verify graph construction starts; next cycle requires a host read preventing cross-cycle pipelining; host graph construction sits on the critical path
failure-modes: pricing idle time with a naive sync probe (0.63 ms) instead of a reorder oracle (1.31 ms); flushing one command buffer per op (serializes host/GPU and regresses); splitting inside a monolithic compiled graph; continuing to optimize host graph-build time once fully hidden behind GPU execution; using too coarse a split interval (N=24 +5.44% vs N=4 +7.56%)
---

## Hardware & Mathematical Mechanism

In lazy-graph runtimes, constructing graph nodes in host memory does **not** enqueue GPU work until an explicit asynchronous submission boundary is reached. During a `draft -> verify` speculative cycle:
1. Host submits the draft graph to the GPU queue.
2. Host constructs the entire 48-layer verify graph before issuing a single submit at the end.
3. The GPU finishes the short draft and sits **idle** waiting for the verify prefix's first command buffer to arrive.

Inserting periodic asynchronous submission boundaries on the running hidden state every $N$ layer visits flushes prefix subgraphs immediately behind the in-flight draft while preserving the runtime's internal command-buffer packing. No kernel, schedule, or reduction changes — outputs remain **100% bitwise identical** (verified across 26 cycles × 4 values of $N$ × 677 tensors).

**Reorder-oracle idle pricing:** To measure exact recoverable idle without sync-probe distortion, reorder execution in a test probe so the verify graph is built *before* submitting the draft:

$$X_{\text{idle}} = t_{\text{build}} - (t_{\text{cycle,oracle}} - t_{\text{cycle,prod}})$$

Here $X_{\text{idle}} = 1.31\text{ ms}$ (`1.28-1.34 ms`) per 1K cycle, whereas a naive sync probe between draft-complete and build-end saw only `0.63 ms` because it missed GPU idle hidden inside the host command-encoding window. Injecting a `1.0 ms` host delay during build added `0.89 ms` to cycle time, confirming host build sat directly on the critical path.

| Split Interval ($N$ layer visits) | Split Points (48 layers) | 1K TPOT Gain | Cycle Time (`ms`) |
| --- | ---: | ---: | ---: |
| Unsplit (`N = 48`) | `0` | baseline | `18.70` |
| `N = 24` | `1` | `+5.44%` | — |
| `N = 12` | `3` | `+7.07%` | — |
| `N = 8` | `5` | `+7.37%` | — |
| **`N = 4`** | **`11`** | **`+7.56%`** (`+5.75%` @ 100K) | **`17.30`** (oracle `17.29`) |

Once `N = 4` hits the `17.29 ms` oracle floor, finer splits (`N = 3, 1`) move cycle time by only `+0.009 / +0.050 ms`. Note that GPU-paced final submission grows with context (`13.1 ms` at 1K vs `18.5 ms` at 100K) while tail wait stays `~2.0 ms`, indicating host throttling by in-flight GPU work.

## Actionable Rule

1. Price recoverable GPU idle with a **reorder oracle** and verify critical-path sensitivity by injecting a small (`1 ms`) host build delay before adding split points.
2. Insert periodic asynchronous submission calls (`N = 4..8` layers) strictly between layer boundaries on the active speculative-verify path (`B = 1`, `1 < L <= 8`), keeping the runtime's default command-buffer packing intact.
3. Stop optimizing host graph-construction time once cycle latency reaches the reorder-oracle floor — further host CPU reductions are hidden behind GPU execution and yield zero wall-time gain.

## Verification & Falsifier

- Assert exact bitwise equality across all output tensors, KV/recurrent states, and generated token sequences for every candidate interval $N$.
- Compare cycle time against the reorder-oracle lower bound (`cycle_split <= cycle_oracle + noise`); falsify if GPU is already continuously busy (zero idle to hide) or if TTFT regresses.

## Pitfalls

- **Not one command buffer per eval:** Forcing an immediate commit/sync per operation serializes host and GPU and is measurably slower than periodic asynchronous split submission.
- **Inapplicable inside monolithic compiled graphs or lookahead decode:** A single top-level compiled graph cannot split mid-forward, and non-speculative loops without per-step host reads can overlap across steps via simple async lookahead instead.
- **Post-optimization stall flip:** If later kernel optimizations make GPU verify faster than host submission, host waits migrate into the split-submit calls and `N` must be re-swept.
