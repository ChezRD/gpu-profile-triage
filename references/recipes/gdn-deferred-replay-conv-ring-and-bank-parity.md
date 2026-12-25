# `gdn-deferred-replay-conv-ring-and-bank-parity`

- **Op:** `decode.speculative-verification`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Sharing one explicit-`fmaf()` recurrence inline across `T=1` decode, speculative `Record`, and deferred `Fold`, combined with ping-pong double-banked record slots (`bank ^ 1`) and exact `tail3(source_history // record[0:commit])` Conv1D folding, guarantees bit-exact multi-turn speculative state without D2D snapshots.

## Mechanism & Math
Non-mutating deferred state rollback (`non-mutating-deferred-state-rollback`) eliminates `160+ MB` D2D state backups, but multi-turn implementations frequently fail 2-turn parity due to three subtle state-boundary bugs:
1. **Compiler FMA contraction drift between `Decode`, `Record`, and `Fold`:** If `T=1` decode unrolls `S[r][c] = alpha * S[r][c] + delta * k[c]` differently from the `Record`/`Fold` loop, `nvcc` may contract or reassociate operations into different `FFMA` trees, causing silent 1-ULP drift that compounds across GDN steps. Using **one shared device inline** with explicit `fmaf()` / `__fmaf_rn()` (`gdn_delta = beta * fmaf(-alpha, proj, v)`, `gdn_update = fmaf(delta, key, alpha * state)`, and fixed pairwise butterfly `gdn_row_sums`) enforces bit-identical arithmetic across all three paths.
2. **Concurrent read/write hazard on deferred replay buffers:** Writing new verify tokens to the same `record` bank that still holds uncommitted `pending.commit` tokens from the previous round causes a RAW/WAR race when folding lazily at the next step. Double-banking (`write_bank = pf.bank ^ 1`) isolates pending accepted tokens from new verify writes at tiny cost (`2 x W` token vectors).
3. **3-tap causal Conv1D off-by-one (`commit in {0, 1, 2, >=3}`):** Rolling back Conv1D state `[t-3, t-2, t-1]` after accepting `commit` of `W` drafted tokens must stitch `tail3(source_history[0..2] || record[0..commit-1])` explicitly (`commit=0` keeps `source[0,1,2]`, `commit=1` shifts `[source[1], source[2], tap(0)]`, `commit=2` shifts `[source[2], tap(0), tap(1)]`, `commit>=3` takes `tap[commit-3..commit-1]`).

## Actionable Rule
1. Extract `head_l2_scale`, `row_partials`, `gdn_row_sums`, `gdn_delta`, and `gdn_update` into a single header inline using explicit `fmaf()` / `__fmaf_rn()` intrinsics shared verbatim by `Decode`, `Record`, and `Fold`.
2. Allocate 2-bank per-slot record storage (`write_bank = pf.bank ^ 1`) for speculative `(key, value, gate, conv)` records so deferred fold reads bank `b` while the current verify writes bank `b ^ 1`.
3. Update 3-tap causal Conv1D state strictly via `tail3(source_history || record[0:commit])` across all four cases (`commit = 0, 1, 2, >= 3`), and test with a mandatory **2-turn replay parity gate** covering `a = 0`, `a = 1`, `a = 2`, and `a = W`.

## Verification & Falsifier
- Verified across speculative `T<=16` GDN implementations using explicit `fmaf()` / `__fmaf_rn()` reduction order and ping-pong record banks.
- **Gate:** Run a 2-turn speculative vs greedy `T=1` parity suite explicitly forcing `commit in {0, 1, 2, W}` across both turns; assert **0-bit difference** (`memcmp == 0`) on final GDN `S`, `conv_state`, and emitted logits.
- **Falsifier:** Any divergence between `T=1` greedy and `Record + Fold` at `commit=1` or `2` indicates either missing `fmaf()` pinning (compiler contraction mismatch), `write_bank` aliasing, or a Conv1D `tail3` indexing bug.

## Pitfalls
- Compiling one TU with `--use_fast_math` and another without it breaks `__fmaf_rn` / `expf` bit-exactness between `Decode` and `Fold`.
- Forgetting `commit == 0` in `tail3` shifts the Conv1D ring even when zero draft tokens were accepted, corrupting Turn 2.
