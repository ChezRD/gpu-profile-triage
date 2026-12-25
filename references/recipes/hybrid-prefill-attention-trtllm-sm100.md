---
id: hybrid-prefill-attention-trtllm-sm100
op: attention.prefill
technique: length-bucketed-prefill-attention-and-sparse-graph-ladder
bottleneck: compute-bound
hardware: 2x NVIDIA sm_100 (Blackwell, TP2)
regime: hybrid linear-attention + full-attention long-context prefill (1K, 8K, 32K) and mixed decode
verdict: CONDITIONAL
effect: A specialized Blackwell MHA prefill kernel loses -44.11% at 1K (20.2K->11.3K tok/s) but gains +19.40% at 8K (46.9K->56.0K) and +95.07% at 32K (29.0K->56.5K); raising chunk size 16K->32K adds +1.43% on the specialized kernel and +12.98% on the tiled baseline, while a sparse graph bucket ladder halves capture time (102.8->49.2 s) and saves 1.15 GiB
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder (head_dim=256)
preconditions: phase-specific prefill-only attention dispatch isolated from decode and linear-attention layers; process-level worker separation for long-prefill vs high-batch decode; sparse graph bucket list preserves all registered workload shapes
failure-modes: applying the specialized MHA kernel globally or to 1K prefill (-44.11% regression); dynamically switching attention backends per batch at runtime (causes high-batch B=108 numerical divergence independent of KV page size 16 vs 32); assuming all Blackwell attention kernels support head_dim=256 with ragged sequence lengths; auto-generating a dense 16K->32K graph ladder (+54 s capture time, +4.43 GiB memory)
---

## Hardware & Mathematical Mechanism

In hybrid models combining linear-attention/GDN layers with periodic full-attention layers, full attention scales quadratically ($O(S^2)$) and dominates long-context prefill on `2x sm_100` TP2. Attention kernel selection is sharply **length-regime dependent**:

| Prompt Length (`B=1` prefill) | Baseline Tiled Attention (`tok/s`) | Specialized Blackwell MHA (`tok/s`) | Delta |
| --- | ---: | ---: | ---: |
| `1K` | `20,228.3` | `11,306.4` | **`-44.11%`** (keep baseline) |
| `8K` | `46,928.8` | `56,033.0` | `+19.40%` |
| `32K` | `28,990.1` | `56,549.8` | **`+95.07%`** |

1. **Chunk-size coupling (`16K -> 32K`):** Removing the two-part split on `32K` prompts saves redundant KV-cache reads and kernel boundaries: `+1.43%` (`56,268 -> 57,074 tok/s`, flat `-0.16%` at `8K`) on the specialized Blackwell MHA kernel, and **`+12.98%`** (`29,005 -> 32,778 tok/s`) on the tiled baseline kernel.
2. **Dynamic switching & high-batch numerical fragility:** Runtime length-threshold switching (`S >= 8192`) preserved `B = 1, 8, 32` decode (`+0.32 / -0.26 / -0.08%`) and `8K / 32K` prefill (`+18.6% / +90.9%`) yet produced non-deterministic output hash drift at high batch (`B = 108`) across both `page_size = 16` and `page_size = 32`. Even standalone runs of the specialized MHA kernel drifted at `B = 108`, restricting safe use to dedicated `B = 1` long-prefill processes.
3. **Sparse captured-graph ladder:** Extending a dense auto-generated graph-capture ladder from `16K` to `32K` added `31` intermediate buckets, inflating capture time from `49 s` to `102.83 s` and graph memory from `5.44` to `9.87 GiB`. Keeping all standard buckets through `16384` and adding only `32768` restored capture time to `49.15 s` and cut graph memory to `8.72 GiB` with `-0.09%` (noise-level) impact on `32K` throughput.

## Actionable Rule

1. Decouple prefill and decode attention kernel selection: never swap the global attention backend when only long-context prefill is bottlenecked.
2. Route short prefill (`<= 1K`), decode, and high-batch traffic (`B > 32`) to the verified tiled attention path; route dedicated `B = 1` long-context (`>= 8K-32K`) prefill to isolated specialized-MHA worker processes rather than runtime per-batch monkeypatching.
3. When expanding chunked-prefill limits to `32768` on tiled-attention mixed-traffic servers, use a **sparse graph bucket ladder** (retain `<= 16384` buckets plus explicit `32768`) to avoid `+54 s` startup capture and multi-GiB graph bloat.

## Verification & Falsifier

- Verify exact frozen output hashes across every prompt-length bucket (`1K, 8K, 32K`) **and** high-batch stress (`B = 108`) over repeated process restarts; seal binary/cache identity so shared JIT caches cannot silently alter kernel binaries.
- Confirm `head_dim = 256` with ragged `seqused_q`/`seqused_k` is natively supported before selecting any alternative attention kernel.
- Measure capture wall time, graph memory footprint, and pooled multi-round bracket medians for every chunk/bucket change.

## Pitfalls

- Passing low-batch (`B = 1, 8, 32`) numerical parity does **not** guarantee high-batch (`B = 108`) exactness when switching attention backends or kernel schedules.
- KV page size (`16` vs `32`) is a memory/throughput parameter, not a correctness repair for high-batch reduction drift.
- Deleting arbitrary captured-graph buckets can alter dispatch geometry and numerics; only omit unexercised intermediate buckets and re-verify the full workload matrix.
