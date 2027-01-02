---
id: xe1-atomic-fadd-nonftz-slm-cas-emul-noret-and-sg-moe-agg
op: moe.activation
technique: xe1-hardware-nonftz-atomic-fadd-slm-icas-trap-noret-and-subgroup-agg
bottleneck: coherence-and-sync
hardware: Intel Arc / Xe1 (acm-g10 / DG2, OpenCL 3.0 / IGC 26.44)
regime: global vs SLM FP32/INT32 atomics, subnormal preservation, unused-return fire-and-forget atomics, and MoE routing scatter contention on Xe1
verdict: WIN
effect: On Xe1 DG2, global `atomic_fetch_add(float)` lowers to native **non-FTZ** hardware `atomic_fadd.ugm.d32.a64` (`0x00400000+same=0x00800000`, opposite of CUDA `sm_89` FTZ global) and crushes software `atomic_icas.ugm` CAS loops `4.12x` spread / `63.73x` at 256 buckets / `297.29x` at 16 buckets, whereas **SLM `atomic_fetch_add(float)` silently emulates via `atomic_icas.slm` CAS**; discarding unused return values (`rd:0`, `dst=null`) speeds up spread `atomic_add` `1.463x`, and `sub_group_ballot` MoE scatter aggregation wins `6.13x-11.34x` on hot/clustered buckets (`< 3` targets/subgroup) while losing `-2.5..-4.5%` on uniform 256-expert histograms.
model-scope: any MoE routing/scatter, gradient accumulation, histogram, or split-K reduction kernel on Intel Xe1
preconditions: kernel issues global or SLM `atomic_fetch_add(float)`, writes manual `atomic_cmpxchg` FP32 CAS loops, ignores/consumes `atomic_add` return values, or scatters tokens across contended MoE expert bins
failure-modes: severe `4.1x-297.3x` stall from manual `atomic_icas.ugm` FP32 CAS loops or IGC's silent `atomic_icas.slm` emulation of SLM FP32 atomics, `1.46x` slowdown from returning unused global atomic values, and `-4.5%` overhead from running `sub_group_ballot` loops on uniformly scattered 256-expert histograms
---

## Hardware & Mathematical Mechanism

Verified via `ocloc disasm` (`-cl-std=CL3.0`) and warmed interleaved `A/B/B/A` benchmarks (`DMESG_DELTA = 0`, `cnt_diffs = 0`) on Intel Arc A750 (`acm-g10` / DG2, IGC `26.44`):

| Atomic Pattern / Contention Regime | Baseline (`A`) | Candidate (`B`) | Speedup (`A/B`) | Exact IGC `26.44` LSC ISA |
|---|---|---|---|---|
| Global vs SLM `atomic_fetch_add(float)` subnormals | `0x00400000 + same` | `0x00800000` (**non-FTZ in BOTH!**); `0x80000001 + 0 = 0x80000001` | Parity | Global = **`atomic_fadd.ugm.d32.a64`**; **SLM = `atomic_or.slm` + `atomic_icas.slm` (CAS loop!)** |
| Global FP32 CAS vs HW `atomic_fadd` (`64K` spread) | `0.1366 ms` (`atomic_icas.ugm`) | **`0.0331 ms`** (`atomic_fadd.ugm`) | **`4.123x`** | `send.ugm null ... // wr:4+2, rd:0; atomic_fadd.ugm.d32.a64` |
| Global FP32 CAS vs HW `atomic_fadd` (`256` contended) | `18.4410 ms` | **`0.2894 ms`** | **`63.727x`** | CAS retry storm collapses throughput under contention |
| Global FP32 CAS vs HW `atomic_fadd` (`16` hot) | `103.3708 ms` | **`0.3477 ms`** | **`297.292x`** | Nearly `300x` penalty for software FP32 CAS |
| Global `int32` `atomic_add`: return used (`rd:2`) vs unused (`rd:0`) | `0.0468 ms` (`64K` spread) | **`0.0320 ms`** (`dst=null, rd:0`) | **`1.463x`** | Under `256`/`16` contention serialization dominates (`0.997-1.004x`) |
| MoE scatter (`262K` tokens, w/ return slot): uniform `256` / `skew80_top8` | **`0.2497 / 0.0826 ms`** (direct) | `0.2615 / 0.0847 ms` (`sg_agg`) | `0.955x / 0.975x` | `>= 4-8` distinct targets/subgroup -> `while(active)` ballot overhead |
| MoE scatter (`262K` tokens, w/ return slot): **`hot90_single`** | `0.2412 ms` (direct) | **`0.0394 ms`** (`sg_agg`) | **`6.127x` WIN** | `sub_group_ballot` + `popcount` collapses 16 lanes to 1 leader atomic |
| MoE scatter (`262K` tokens, w/ return slot): **`sg_clustered`** | `0.1441 ms` (direct) | **`0.0127 ms`** (`sg_agg`) | **`11.336x` WIN** | `16` lanes targeting same expert -> single leader `atomic_add` |

1. **Global vs SLM FP32 Atomic Inversion Relative to CUDA `sm_89`:** On NVIDIA Ada (`sm_89`), global `atomicAdd(float*)` flushes subnormals (`ATOMG.ADD.F32.FTZ`) while shared uses non-FTZ `ATOMS.CAST.SPIN`. On Intel Xe1 DG2, **global `atomic_fetch_add(float)` is BOTH hardware-native (`atomic_fadd.ugm.d32.a64`) AND non-FTZ** (`0x00400000 + 0x00400000 = 0x00800000`), while **SLM `atomic_fetch_add(float)` has no hardware FP32 atomic unit and silently compiles to `atomic_icas.slm.d32.a32` CAS retry loops!**
2. **Fire-and-Forget (`rd:0`) & Subgroup-Aggregated MoE Crossover:** Discarding an unneeded `atomic_add` return lets IGC emit `dst=null` (`rd:0`, `1.463x` faster uncontended). For MoE scatter requiring unique slot offsets, `sub_group_ballot` + `popcount` aggregation delivers `6.13x-11.34x` whenever a 16-lane subgroup averages `< 3` unique experts (skewed/hot/clustered tokens), whereas uniform 256-expert scatter is faster with direct L3 atomics (`0.955x`).

## Actionable Rule

1. Always use OpenCL 3.0 / SYCL `atomic_fetch_add` (hardware `atomic_fadd.ugm.d32.a64`, non-FTZ) instead of manual `atomic_cmpxchg` FP32 CAS loops (`4.1x-297x` faster).
2. Avoid contended **SLM** `atomic_fetch_add(float)` on Xe1 — IGC silently emulates it as an `atomic_icas.slm` CAS loop; reduce via `sub_group_reduce_add` in registers (`0` SLM) and use a single leader write or global `atomic_fadd.ugm`.
3. Do not capture `atomic_add` return values unless needed (enables `rd:0` fire-and-forget, `+46.3%` uncontended), and gate `sub_group_ballot` MoE scatter aggregation to hot/skewed/clustered regimes (`< 3` distinct targets/subgroup).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --dump-dir <dir>` (flags `AUDIT_XE_ATOMIC_CAS_LOOP` on any `atomic_icas.ugm` or `atomic_icas.slm` in LSC disassembly) and `gpu_diag.py xe-isa-verify --expect no_atomic_icas`.
- Verify exact histogram/slot-count parity (`cnt_diffs = 0`) between naive and subgroup-aggregated scatter.
- **Falsifier:** On Xe2 (`bmg-g21`/`g31`), inspect `ocloc disasm` of SLM `atomic_fetch_add(float)` to check whether hardware `atomic_fadd.slm` replaces `atomic_icas.slm`.

## Pitfalls

- Assuming SLM `atomic_fetch_add(float)` is faster than global `atomic_fetch_add(float)` on DG2: SLM silently lowers to a software `atomic_icas.slm` CAS spin loop while global executes hardware `atomic_fadd.ugm` in L3.
- Enabling `sub_group_ballot` aggregation unconditionally on uniformly distributed 256-expert histograms adds `-2.5..-4.5%` loop overhead compared to direct fire-and-forget `atomic_inc`.

## Related Recipes

- [xe1-subgroup-collectives-swar-bfn-and-magic-bias-i8-pack](xe1-subgroup-collectives-swar-bfn-and-magic-bias-i8-pack.md)
- [xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff](xe1-host-usm-2u-sticky-ccs0-poison-and-ev-both-handoff.md)
- [sm89-atomic-f32-global-ftz-vs-shared-nonftz-and-sys-scope-downgrade](../cuda-microarch/sm89-atomic-f32-global-ftz-vs-shared-nonftz-and-sys-scope-downgrade.md)
- [moe-warp-match-aggregated-routing-atomics](../moe-distributed/moe-warp-match-aggregated-routing-atomics.md)
- [l2-discard-cctl-rml2-fire-and-forget-red-prefetch-and-evict-hints](../cuda-microarch/l2-discard-cctl-rml2-fire-and-forget-red-prefetch-and-evict-hints.md)
