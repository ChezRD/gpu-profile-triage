---
id: minicpm-tapped-causal-block-and-prefix-rollback
op: e2e.pipeline
technique: synchronized-kv-and-hidden-tap-prefix-rollback
bottleneck: accuracy-parity
hardware: GPU (architecture-agnostic, tested on Apple Silicon unified-memory GPU BF16)
regime: speculative verification with intermediate hidden-state taps across causal transformer blocks
verdict: CONDITIONAL
effect: Commits strictly the accepted prefix [0..r] across every KV-cache layer and every intermediate hidden-state tap buffer on speculative rejection, preserving exact serial-decode logits and cache lengths without guaranteeing net speedup on its own.
model-scope: speculative decoders with intermediate hidden-state taps (e.g., EAGLE, MTP, or looped causal blocks)
preconditions: speculative verification processes L proposed tokens in one causal block; every stateful side-output (KV cache per layer, hidden-state tap buffers, and any recurrent/conv windows) supports exact prefix truncation to accepted length a in [1, L]
failure-modes: rolling back KV cache lengths while leaving rejected draft tokens in tapped hidden-state buffers corrupts the next draft/verify cycle; off-by-one rollback at first (a=1), middle, or last (a=L) accepted positions causes silent cache-length drift; assuming correct rollback alone yields wall-time speedup when acceptance rate or verify overhead is unfavorable
---

## Hardware & Mathematical Mechanism

In speculative decoding with draft length $K$ ($L = K + 1$ verified positions including the bonus token), a single causal verification pass updates two coupled classes of persistent state:
1. **Per-layer KV caches** spanning positions $[t, t + L - 1]$.
2. **Intermediate hidden-state taps** (and any causal conv/SSM windows) extracted from internal blocks to feed the draft head or next speculative cycle.

If the verifier accepts $a \in \{1, \dots, L\}$ tokens (rejecting draft positions $a, \dots, L-1$), mathematical equivalence to serial autoregressive decode requires that **every** state store expose the exact prefix state corresponding to length $t + a$:

$$\text{KV}_\ell \leftarrow \text{KV}_\ell[:t + a], \qquad H_{\text{tap}} \leftarrow H_{\text{tap}}[:t + a] \quad (\text{or exact last accepted vector } H_{\text{tap}}[t + a - 1])$$

Rolling back KV caches while leaving $H_{\text{tap}}$ pointing at position $t + L - 1$ (or misaligned by $\pm 1$) silently feeds corrupted hidden states into subsequent draft generation, collapsing acceptance rate or corrupting verified outputs when taps re-enter looped layers.

## Actionable Rule

1. Maintain a single authoritative committed-prefix cursor `committed_len` shared across all KV layers, hidden-state tap buffers, and recurrent/conv states.
2. On verification returning accepted count $a \in [1, L]$, atomically commit strictly positions $[0, a)$ across every KV layer and every hidden-state tap, discarding positions $[a, L)$ before the next draft step reads any state.
3. Explicitly test all three boundary rejection points — first position ($a = 1$, immediate rejection), middle position ($1 < a < L$), and full acceptance ($a = L$) — verifying exact state equivalence against serial 1-token decoding.

## Verification & Falsifier

- Force synthetic rejection at the first, middle, and last proposed draft positions and assert:
  1. Every KV cache layer length equals $t + a$ and contents match serial decode identically.
  2. Every tapped hidden state matches the serial decode hidden state at position $t + a - 1$.
  3. Next-step target logits match serial decode exactly (or within exact non-deterministic kernel tolerance if verification is non-bit-exact).
- Measure end-to-end throughput independently: verify whether mean accepted tokens per cycle and verify-step cost actually beat serial decode (exact rollback is a correctness prerequisite, not a sufficient condition for speedup).

## Pitfalls

- Updating KV length metadata without overwriting or masking stale tail entries can break attention kernels that read up to a padded tile boundary rather than exact sequence length.
- Models with hybrid layers (e.g., sliding-window attention + full attention + conv/SSM state) require snapshotting/rolling back fixed-size ring buffers in addition to append-only KV caches.
- Correct prefix rollback fixes semantic corruption but cannot rescue a speculative pipeline whose acceptance rate is too low to amortize multi-row verification cost.
