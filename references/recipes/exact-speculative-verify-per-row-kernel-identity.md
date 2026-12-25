---
id: exact-speculative-verify-per-row-kernel-identity
op: decode.speculative-verification
technique: per-row-reduction-identical-multirow-verify-kernels
bottleneck: accuracy-parity
hardware: Apple Silicon unified-memory GPU (80-core M5 Ultra, 96 GB unified memory)
regime: greedy speculative decode verification (B=1, L=2..4 verify rows, contexts 1K-100K, sparse MoE with hybrid attention)
verdict: WIN
effect: Preserves bit-exact array equality with L sequential 1-row steps across full-vocab logits, KV rows, and conv states at 1K-100K contexts (eliminating 0.35-3.84 max-abs drift), cutting decode latency by 16.0% end-to-end (598.72 -> 503.12 s; +16.9%-+18.0% paired TPOT).
model-scope: any greedy speculative decoder (dense or sparse MoE, hybrid sliding/full attention, looped layers) requiring token-identical output to 1-row decode
preconditions: greedy (argmax) verification against 1-row decode reference; custom kernels can replicate the exact 1-row reduction tile/split structure across L verify rows; per-row KV and conv states support exact partial rollback
failure-modes: assuming batched `[L, 1, K]` matmul dispatches to the 1-row GEMV kernel (dispatchers fold M=L into a GEMM with different reduction order); folding verify rows into attention heads alters 2-pass split-KV block counts at long context; copying math without exact tile/reduction parameters breaks bit equality; launching exact multi-row attention with independent KV streams reads KV Lx (2.99x read floor at 100K) until rows share a threadgroup/CTA; short 128-256 token checks miss argmax divergences emerging at 8192 tokens
---

## Hardware & Mathematical Mechanism

Greedy speculative decoding accepts a draft token only when the target model's argmax matches. Bit-exact token identity with standard 1-row decode holds **if and only if** the $L$-row verification pass computes identical floating-point values (same reduction tree order) as $L$ sequential 1-row decode steps.

Across operators, divergence isolates cleanly to **reductions**:
- **Row-local ops remain bit-identical across $L$:** RMSNorm, elementwise activations, router top-$k$, unsorted expert gathered matmuls, and tiny fixed-$K$ matmuls.
- **Reduction ops diverge when shape-based dispatch switches kernels:**
  1. **Dense projections, LM head, FP32 router:** Batched `[L, 1, K]` inputs (contiguous, padded batch stride, or strided views) get folded by vendor dispatchers into an $M=L$ GEMM whose $K$-reduction tiling differs from the $M=1$ GEMV kernel (measured non-exact max-abs error: 0.35-3.84, 0 rows equal).
  2. **Looped/stacked projections:** When 1-row decode already runs as a fixed $M=3$ GEMM, only executing the same $M=3$ kernel per verify row preserves reduction order.
  3. **Long-context decode attention:** Folding $L$ verify rows into the head dimension changes the 2-pass split-KV block count, altering floating-point reduction order and online-softmax rescaling.

**Exact single-launch multi-row solution:** Launch one grid covering all $L$ verify rows where each row executes the exact 1-row reduction template:
- **Multi-row exact GEMV:** Replicate the 1-row GEMV threadgroup/tile geometry (`BM=8 if N>=4096 else 4, BN=1, SM=1, SN=32, TM=TN=4`; for $K \ge 16N$: `BM=1, BN=8`) across rows in one launch. Cost of exactness is minimal: LM head at $L=3$ took **0.88 ms** (exact multi-row) vs **6.85 ms** (3 separate GEMVs) vs **0.82 ms** (non-exact $M=3$ GEMM).
- **Multi-row exact 2-pass decode attention:** Assign each verify row its causal key range, sinks, and mask while pinning the exact 1-row split block count (e.g., 128 blocks at $\ge 1024$ keys, 1-pass below).

Crucially, **one launch does not imply one memory read**: launching independent per-row CTAs for attention still streams KV $L\times$ (2.99x the read floor at 100K context), and ungrouped MoE expert GEMVs re-read repeated experts. Placing all $L$ verify rows in a shared threadgroup/CTA for KV reuse and using tile-major expert dispatch removes redundant reads while keeping the exact per-row reduction order intact.

## Actionable Rule

1. Capture real 1-row decode inputs eagerly and diff every operator class at $L=2, 3, 4$ against sequential 1-row execution using strict bit equality (`array_equal`), never a float tolerance.
2. Keep row-local operators batched; replace only diverging reduction operators with multi-row kernels that replicate the 1-row dispatcher's exact tile dimensions and split-KV block counts.
3. Probe dispatcher shape thresholds across $N$ and $T_{kv}$, gating the custom exact kernel strictly on the verified range and falling back to per-row calls outside it.
4. Measure memory read traffic (not just launch count) at long context; co-locate verify rows inside one threadgroup/CTA to share KV loads and order MoE expert tiles to deduplicate repeated weight reads.
5. Validate token-for-token identity at full production output lengths (e.g., 8192 tokens with EOS disabled) across short and long contexts.

## Verification & Falsifier

- Assert exact bit equality across full-vocabulary logits, KV rows, conv states, and rolled-back partial states for $L \in \{2, 3, 4\}$ at 1K, 10K, and 100K context lengths.
- Confirm end-to-end paired TPOT speedup across both short and long contexts, and verify low-acceptance prompts separately (exactness preserves tokens, not acceptance: e.g., 1.38 accepted tokens/cycle slowed TPOT from 18.41 -> 19.87 ms).

## Pitfalls

- Shape-threshold dispatch tables change across driver/runtime versions and GPU generations; re-probe GEMV/GEMM and 1-pass/2-pass attention thresholds on every hardware/runtime change.
- Short 128-256 token tests often pass while 8192-token greedy rollouts diverge due to rare near-tie argmax flips.
- This strict bit-exact constraint applies to greedy verification; stochastic speculative sampling uses probability-ratio acceptance and does not require bit-exact argmax parity.
