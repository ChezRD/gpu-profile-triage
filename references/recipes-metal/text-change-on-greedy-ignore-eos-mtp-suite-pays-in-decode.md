---
id: text-change-on-greedy-ignore-eos-mtp-suite-pays-in-decode
op: campaign.method
technique: bit-exact-vs-faithful-numerics-selection-under-speculative-decoding
bottleneck: measurement
hardware: Apple Silicon unified-memory GPU (M5 Ultra, 80-core GPU, 96 GB)
regime: small fixed greedy prompt suite (1k/10k/100k contexts x 1024/8192 tokens), ignore-EOS generation, speculative decoding (draft depth 2)
verdict: ANTI
effect: A faithful <=1-ULP sliding-window prefill kernel (2.39-2.54x op speedup, -6.7% 100k TTFT) flipped greedy trajectories within 7-18 tokens, cutting draft acceptance -4.2% to -10.2%, raising 8192-token TPOT +4.3% to +10.8% (+12.1 s decode loss vs -3.6 s TTFT win), and triggering post-answer repetition loops.
model-scope: any
preconditions: Non-bit-exact kernel change on the path producing sampled logits, small fixed greedy prompt set, speculative decoding whose step count depends on draft acceptance of the generated text, long ignore-EOS generations extending past natural answer completion, and strict zero-degeneration admission.
failure-modes: Treating a TTFT-only speedup as an end-to-end suite win; screening non-bit-exact speculative changes only on short 128-1024-token prefixes (post-answer loops start after token ~1200-2200); mistaking a post-EOS loop for a kernel/state bug; counting fast degenerate repetition (-29.2% TPOT) as a real speedup.
---

## Hardware & Mathematical Mechanism
Under greedy speculative decoding, total decode latency is governed by:
`t_decode = (N_tokens / E[accepted_tokens_per_cycle]) * t_cycle`

Here `E[accepted_tokens_per_cycle]` depends strongly on the **exact sequence of generated tokens**, not just hardware speed. Any **non-bit-exact** change—even a mathematically faithful `<= 1` ULP kernel whose error vs FP32 is `<= 1.00x` baseline—flips the first near-tie greedy argmax within `7–18` tokens (e.g., at logit margin `0.062` on token 29) and replaces the entire downstream trajectory.

Three coupled statistical effects turn a genuine prefill speedup into a net end-to-end loss on small fixed greedy `ignore-EOS` suites:
1. **Selection-biased baseline acceptance:** Baseline trajectories that survived prior optimization rounds tend to have above-average draft acceptance. Two independent faithful perturbations both dropped tokens/cycle on all 3 prompts (`-5.4% / -10.2% / -4.2%` and control `-2.9% / -4.6% / -1.1%`), inflating 8192-token TPOT by `+6.3% / +10.8% / +4.3%`—a `+12.1 s` decode penalty that swamped a `-3.6 s` (`-6.7%` 100k) TTFT gain.
2. **Post-answer `ignore-EOS` degeneration amplification:** When generation is forced to `8192` tokens past a natural answer ending at ~`1200–2234` tokens, flat post-EOS logit distributions (e.g., margin `0.82`) can tip perturbed trajectories into self-copying loops (distinct-4gram `0.341` or `0.56`, alpha-word fraction `0.48`) even with zero state corruption (teacher-forced agreement with baseline remained `8140 / 8188` tokens, median disagreement gap `0.073`).
3. **Degenerate-text speedup illusion:** Repetitive loops are trivially easy for the drafter to predict; a garbled 1k/8192 output recorded an artificial `-29.17%` TPOT improvement despite being unusable text.

## Actionable Rule
1. On small fixed greedy `ignore-EOS` speculative suites, **prefer bit-exact kernels** (zero trajectory divergence; eliminates both acceptance variance and post-EOS loop risk).
2. Before evaluating any faithful (text-changing) kernel on such a suite, generate every prompt at **full production length** (`8192` tokens) with the kernel ON and OFF, comparing per-cell `tokens_per_cycle`, TPOT, and repetition/garble metrics—never screen only on `128–1024`-token prefixes.
3. For long `ignore-EOS` trajectories that trip degeneration checks, locate the first natural end-of-answer token and inspect post-answer drift separately from teacher-forced state parity before misdiagnosing a kernel bug.
4. Calibrate any tolerance for text-changing optimizations using a **null distribution** of multiple independent `<= 1`-ULP faithful perturbations rather than comparing against a single selection-biased baseline text.

## Verification & Falsifier
- **Teacher-forced vs free-running split:** Run teacher-forced comparison on the exact same trajectory to distinguish true kernel/state bugs from benign near-tie trajectory divergence (here `8140 / 8188` matched at median gap `0.073`).
- **Full-length degeneration & acceptance audit:** Compute `distinct-4gram`, alpha-word ratio, and `tokens_per_cycle` across full `8192`-token generations; reject any apparent TPOT speedup accompanied by a drop in `distinct-4gram`.

## Pitfalls
- **Where this does NOT bind:** Non-speculative decode, TTFT-dominated workloads, or large multi-prompt/sampled benchmarks with natural EOS stopping—where draft acceptance averages cleanly over text content and a `2.4x` faithful prefill kernel wins cleanly.
- **Draft-only changes under exact verify:** Modifying only the draft model under a bit-exact verifier keeps the output text identical, isolating draft acceptance changes from text-trajectory bias.
