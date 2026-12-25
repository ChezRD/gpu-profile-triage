---
id: non-mutating-deferred-state-rollback
op: decode.speculative-verification
technique: read-only-speculative-state-and-deferred-replay
bottleneck: memory-bandwidth
hardware: GPU (architecture-agnostic; verified on NVIDIA CUDA GPUs)
regime: speculative decoding on recurrent/hybrid architectures (GDN, SSM, Conv1D) with per-round rollback on draft rejection
verdict: WIN
effect: Keeping committed recurrent state read-only during speculative draft/verify and replaying only the accepted 0..a-1 tokens in registers/SMEM eliminates 160+ MB of global D2D state snapshot copies per speculative round while preserving bit-exact state progression.
model-scope: hybrid linear-attention (GDN/SSM/Conv1D) + full-attention decoders under speculative decoding
preconditions: Speculative verification proposes W draft tokens of which a <= W are accepted; recurrent state tensors (e.g., Conv1D rings, GDN/SSM hidden matrices) are too large to duplicate cheaply every round via D2D memcpy.
failure-modes: Mutating committed recurrent state in-place during drafting forces either full 160+ MB backup snapshots before each round or expensive full-prefix recomputation upon rejection; failing to handle the a=0 or a=W boundary corrupts subsequent tokens.
---

## Hardware & Mathematical Mechanism

Unlike standard KV-cache attention—where rolling back rejected speculative tokens requires only decrementing a sequence-length pointer—recurrent layers (Gated DeltaNet, SSMs, causal Conv1D) mutate fixed-size state tensors $S \in \mathbb{R}^{H \times d_k \times d_v}$ in place at every step. Across all layers, total recurrent state commonly exceeds **160 MB**.

Naively snapshotting $S_{\text{committed}} \rightarrow S_{\text{backup}}$ via device-to-device copies before every speculative round consumes $2 \times |S| \ge 320\text{ MB}$ of DRAM traffic per round (read + write), plus restore traffic on any rejection (`a < W`). At `288–1000 GB/s`, that single bookkeeping tax costs `0.3–1.1+ ms` per round before useful math even runs.

Because speculative verification already computes per-token inputs $(q_t, k_t, v_t, \beta_t, g_t)$ for $t \in \{0, \dots, W-1\}$, the recurrent update is deterministic and cheap to advance over the small accepted prefix $0 \dots a-1$:
- During draft and verification, kernels read $S_{\text{committed}}$ **read-only** and write speculative outputs/intermediates to a lightweight scratch buffer `state_tmp` (or keep intermediate states in registers/SMEM across the $W$-token tile).
- Once verification determines accepted count $a \in [0, W]$, a commit pass replays only the accepted $0 \dots a-1$ tokens in registers/SMEM to advance $S_{\text{committed}}$ in place (or commits every $N$ tokens), performing **zero** full-state D2D backup/restore copies.

## Actionable Rule

1. Treat `S_committed` as strictly read-only throughout speculative draft and verify kernels; never mutate committed recurrent state speculatively before acceptance is known.
2. Direct speculative state updates into registers, shared memory, or a bounded temporary workspace (`state_tmp`), then commit only the accepted prefix `0..a-1` back into `S_committed`.
3. Handle all acceptance boundary counts ($a = 0$, $0 < a < W$, $a = W$) uniformly without triggering global D2D snapshot or restore kernels.

## Verification & Falsifier

- Trace a multi-round speculative decode in `nsys` and confirm full-state `cudaMemcpyDeviceToDevice` call count and transferred bytes drop to zero per speculative round.
- Verify **100% bit-exact** output and final recurrent state parity over multi-turn sequences against non-speculative greedy decode, explicitly covering partial rejections (`0 < a < W`), zero-accept (`a = 0`), and full-accept (`a = W`) boundaries.

## Pitfalls

- Sharing a single buffer for `S_committed` and `state_tmp` creates read-after-write hazards across concurrent thread blocks if speculative reads overlap commit writes; keep separate committed and scratch storage or synchronize across kernel boundaries.
- Replaying accepted tokens with a different FP32/BF16 accumulation order than the verification kernel breaks bit-exactness and causes subtle logit drift over long generations.
- Deferring state commit across too many steps $N$ increases register/SMEM pressure or requires storing $N$ per-token projection vectors; size $N$ to fit within on-chip SRAM.
