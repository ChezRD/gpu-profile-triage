---
id: tap-conditioned-draft-verify-is-a-dependency-chain
op: decode.speculative-schedule
technique: dependency-graph-scheduling
bottleneck: host-sync
hardware: Apple Silicon unified-memory GPU + neural coprocessor (NPU, 16 GiB)
regime: alternating speculative draft and target verification rounds where the drafter consumes target hidden taps and correction tokens
verdict: ANTI
effect: A speculative drafter that consumes the target's verification correction token and intermediate hidden-state taps has a strict RAW data dependency on the completed verification pass, making concurrent GPU/NPU overlap of draft(t+1) with verify(t) impossible.
model-scope: speculative decoder with hidden-tap-conditioned drafter (EAGLE / MTP / tap-conditioned draft head)
preconditions: scheduling heterogeneous GPU + NPU or multi-stream overlap between speculative draft and target verification rounds
failure-modes: designing pipelined or concurrent accelerator overlap assuming draft(t+1) can start while verify(t) is still executing; overlooking synchronization barriers needed to publish verified hidden taps and the accepted/correction token before draft launch
---

## Hardware & Mathematical Mechanism
Asynchronous pipelining or heterogeneous GPU/NPU overlap requires two tasks $A$ and $B$ to have no read-after-write (RAW) dependency edge $A \to B$. In tap-conditioned speculative decoding, the dataflow across round $t$ is strictly serial:
$$\text{Verify}_t \;\xrightarrow{\;\text{correction token } y_t,\; \text{accepted hidden taps } H_t\;}\; \text{Draft}_{t+1} \;\xrightarrow{\;\text{proposals } \hat{y}_{t+1, 1..K}\;}\; \text{Verify}_{t+1}$$
Because $\text{Draft}_{t+1}$ cannot even determine **which** token index $a \in \{1, \dots, K+1\}$ was accepted, **what** correction token $y_t$ was sampled by the target, or **which** target hidden-state slice $H_t[a-1]$ to condition on until $\text{Verify}_t$ finishes, there is zero mathematical slack to overlap $\text{Draft}_{t+1}$ with $\text{Verify}_t$ on a second accelerator (e.g., running the draft on an NPU while the GPU executes verify).

Total critical-path cycle time therefore stays strictly additive:
$$t_{\text{cycle}} = t_{\text{verify}} + t_{\text{sync\_handoff}} + t_{\text{draft}}$$
Offloading the draft to a secondary accelerator only helps if $t_{\text{draft,accel}} + t_{\text{handoff}} < t_{\text{draft,GPU}}$, not via parallel overlap with verification.

## Actionable Rule
1. Trace the exact producer tensor and synchronization barrier for every input to the speculative drafter (correction token, accepted length, and intermediate hidden taps) before designing multi-stream or multi-accelerator overlap.
2. Only schedule concurrent overlap for operations whose inputs are strictly independent of the in-flight verification result (e.g., speculative pre-computation along a single predicted branch if waste is budgeted, or asynchronous host logging/detokenization).
3. To shorten a tap-conditioned cycle, optimize the serial critical path directly ($t_{\text{verify}}$ via shared-KV/batched kernels, $t_{\text{draft}}$ via quantized draft heads, and rollback recompute elimination).

## Verification & Falsifier
- Construct the explicit tensor-level DAG of one verify + draft round and verify whether any input of `Draft(t+1)` is available prior to the completion of `Verify(t)`.
- Measure cross-accelerator handoff/synchronization latency (`t_sync_handoff`) on device before attempting serial offload of `Draft(t+1)` to an NPU or secondary stream.

## Pitfalls
- Assuming speculative draft + verify behaves like independent pipeline stages that can run concurrently on GPU and NPU.
- Ignoring the memory-visibility / command-buffer sync penalty when bouncing a small serial draft between GPU and NPU, which can exceed the draft's entire execution time.
