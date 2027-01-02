# `three-way-hybrid-speculative-tree-mtp-diffusion-suffix`

- **Op:** `decode.speculative-schedule`
- **Bottleneck:** `scheduling`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Splicing a GPU suffix/n-gram trie branch (for medium `4-6` token matches) directly into a fixed `M=24` verification tree alongside an MTP-anchored block-diffusion spine and top-K MTP root alternatives—instead of brittle binary either/or drafter switching—captures long-range verbatim repetitions beyond sliding-window attention (`> 8K`, past `SW=8192`) at `~0 ms` extra draft cost without sacrificing neural coverage.

## Mechanism & Math
Production speculative engines often wire a model-free suffix/n-gram cache (e.g., GPU SuffixCache / K4V / N-gram Trie) as a **mutually exclusive override** in front of the neural block drafter: either the suffix match exceeds a high threshold and replaces the entire neural draft, or it is ignored completely. That binary switch fails on two common regimes:
1. **Long contexts beyond the drafter's sliding window (`L_ctx > 8K`, past `SW=8192`):** A neural block drafter with `SW=8192` cannot see verbatim code/document spans from `10K–64K` earlier, while a GPU suffix trie spans the entire sequence in `< 20 us`.
2. **Medium-confidence suffix hits (`4-6` tokens):** Full override risks discarding a strong neural continuation when the historical repetition diverges after 4 tokens, whereas staying silent forfeits 4–6 free exact tokens whenever the repetition holds.

Modern hybrid speculative trees (combining native MTP + parallel block diffusion + suffix/n-gram tries under a single tree-attention mask) solve this by **budget-partitioned 3-way tree fusion** inside one fixed target verify batch (e.g., `M=24`, chosen below the verify tile cliff — see [speculative-tree-tile-cliff-and-marginal-survival-stop](speculative-tree-tile-cliff-and-marginal-survival-stop.md)):
- **Spine (`~12-16` nodes):** Parallel block-diffusion / DSpine chain anchored by `[next_id, T1_mtp, MASK, ...]` (see [dmtp-cooperative-mtp-anchor-feeding-and-stream-overlap](dmtp-cooperative-mtp-anchor-feeding-and-stream-overlap.md)).
- **Root Fallback Fan (`~3-6` nodes at `d=0..1`):** Top-K alternative tokens from native MTP (plus optional batched step-2 `d=1` ensemble) protecting against position-1 misses.
- **Spliced Suffix/K4V Branch (`~4-6` nodes):** When GPU suffix lookup returns a medium match (`4-6` tokens), splice that prefix-deduplicated branch directly onto the shared tree root (or matching interior prefix node) inside the **same** `M=24` tree mask! Deduplicating shared prefix tokens avoids wasting verify slots, and verification remains 100% lossless (`off == verify` bit-exact).

## Actionable Rule
1. Replace binary `if (suffix_hit) use_suffix_else_neural()` dispatch with **prefix-deduplicated 3-way tree merging** inside the existing fixed verify budget (`M=16` or `M=24`), reserving full suffix override only for very long high-confidence exact copies (`>= 12-16` tokens).
2. Keep suffix trie lookup, prefix deduplication, and tree-mask construction **100% GPU-resident** inside the captured CUDA Graph (0 D2H syncs, `< 30 us`).
3. Measure across BOTH short-prompt (`< 4K`) and long-context (`16K–64K`, beyond `SW=8192`) workloads, verifying that adding the suffix branch never pushes verify `M` across a quantized GEMM / MoE tile cliff.

## Verification & Falsifier
- **Evidence:** SuffixDecoding / N-gram Trie hybrid trees consistently boost acceptance length on repetitive code, editing, tool-use, and long-document continuation workloads without adding neural draft latency, while keeping neural coverage intact on novel prose (unlike standalone prompt lookup, which hits a `1.08-1.28` $\tau$ floor on non-repetitive text — see [prompt-lookup-speculation-acceptance-floor](../../recipes-metal/prompt-lookup-speculation-acceptance-floor.md)).
- **Falsifier:** If splicing a suffix branch steals slots from high-survival neural spine nodes (reducing $\tau$ on non-repetitive reasoning traces) or forces a larger verify tile (`M=16 -> M=24` when `M=24` crosses a verify cliff), gate branch insertion by suffix match length (`len >= 4`) and keep total `M` inside the winning verify tile bucket.

## Pitfalls
- Inserting suffix tokens without **prefix deduplication** against the neural spine wastes verify slots on identical tokens at `d=0..2`.
- Exceeding the static CUDA Graph verify budget `M` dynamically breaks graph capture or triggers a slow fallback; always pack all 3 sources into a fixed max-`M` tree buffer with masked inactive slots.
