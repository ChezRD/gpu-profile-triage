---
id: prefill-fp8-role-widen-unblocked-by-triton-actquant
op: gemm.projection
technique: fused-per-token-fp8-act-quant-unblocking-skinny-gemm-widening
bottleneck: compute-bound
hardware: NVIDIA sm_120 (Blackwell 8 GB)
regime: prefill, batch=1, T=4096, rowwise FP8 projections under static GPU graph capture
verdict: CONDITIONAL
effect: Replacing unfused multi-pass `amax / divide / cast` activation quantization with a single-pass fused per-token E4M3 kernel accelerates the quant op 39.7x (0.717 -> 0.018 ms at M=4096, K=2048, bit-exact; +3.2% Amdahl ceiling 8833 -> 9112 tok/s before widening) and flips all four skinny FP8 projection roles from 0.74-0.88x slower than BF16 to 1.73-1.96x faster, delivering +18.9% to +31.9% 4K prefill throughput at identical 99.2% parity.
model-scope: hybrid linear-attention (GDN/SSM) + full-attention decoder
preconditions: Hardware supporting rowwise FP8 Tensor Core GEMMs (sm_120), single-pass fused per-token FP8 activation quantization kernel available, per-role and per-layer precision masking supported, and end-to-end teacher-forced parity verification for every composed precision mask.
failure-modes: Benchmarking skinny FP8 GEMMs with an unfused multi-pass amax/divide/cast activation quantizer (falsely measures 0.74-0.88x slower than BF16 and prematurely blocks widening); assuming per-role FP8 accuracy flips compose additively (they are non-monotonic); reusing layer outlier masks across different models or checkpoints; comparing absolute tok/s across sessions on thermally noisy 8 GB mobile GPUs.
---

## Hardware & Mathematical Mechanism
Dynamic rowwise FP8 prefill GEMMs execute two steps per projection: (1) per-token E4M3 activation quantization (`amax`, scale computation, divide/clamp, cast), followed by (2) rowwise FP8 Tensor Core GEMM.

On skinny projections (`K, N in {2048, 6144}`, `M = 4096`), unfused multi-pass activation quantization (separate `abs/max`, division, and FP8 cast kernels reading/writing `[M, K]` multiple times, `0.717 ms/op`) consumes more time than the FP8 GEMM saves over BF16—making FP8 appear **slower** than BF16. Replacing it with a **single-pass fused per-token E4M3 quantization kernel** ($s_i = \max(\max_j |X_{i,j}| / 448.0, \epsilon)$, loading each row once into registers/SMEM -> **`0.018 ms` = `39.7x` faster**, bit-exact, zero host syncs; standalone Amdahl ceiling `+3.2%` `8833 -> 9112 tok/s` across 23 layers before widening) inverts the cost balance across all four skinny roles at `M = 4096`:

| Projection Role (`M = 4096`) | FP8 + Unfused Act-Quant (vs BF16) | FP8 + Fused 1-Pass Act-Quant (vs BF16) |
| --- | --- | --- |
| `full.o` (`K=2048, N=2048`) | `0.74x` (slower) | **`1.76x`** |
| `mlp.down` (`K=6144, N=2048`) | `0.79x` (slower) | **`1.93x`** |
| `gdn.in_proj_qkv` (`K=2048, N=6144`) | `1.19x` | **`1.96x`** |
| `gdn.out_proj` (`K=2048, N=2048`) | `0.88x` (slower) | **`1.73x`** |

**Non-monotonic FP8 precision composition:** Under a tight teacher-forced parity budget (BF16 baseline `127/128 = 99.2%`), quantizing additional projection roles does **not** degrade accuracy monotonically or additively:
- Single-role all-layer FP8: `gdn_out` `127/128` (free), `gdn_qkv` `126/128`, `mlp_gate_up` `125/128`, `full_o` `125/128`, `mlp_down` `125/128`.
- Outlier layer sensitivity varies by role: masking layer 15 recovers `mlp_gate_up` and `full_o` (`-> 126/128`), whereas `mlp_down`'s sensitive layer lies in layers `0–11`.
- Non-monotonic interaction: `gdn_out + gdn_qkv` alone drops to `125/128`, yet composing **`mlp_gate_up(skip L15) + gdn_out + gdn_qkv`** recovers back to **`127/128 = 99.2%`** (matching BF16) while delivering **`+18.9%` to `+31.9%`** 4K prefill throughput over BF16 (`+30.1%` over `gate_up`-only FP8) and zero decode regression (`85.3 vs 84.7 tok/s`, decode remains BF16 below `min_T`).

## Actionable Rule
1. Always fuse per-token E4M3 activation quantization into a single memory pass **before** evaluating whether skinny linear projections benefit from FP8 GEMMs; never judge FP8 viability with an unfused multi-pass quantizer.
2. When widening FP8 across roles (`mlp_gate_up`, `gdn_out`, `gdn_qkv`, `full_o`, `mlp_down`), bisect outlier layers per role individually and **always validate the exact composed role+layer mask** end-to-end rather than assuming additive error.
3. On thermally constrained mobile GPUs (e.g., 8 GB laptop `sm_120`), evaluate prefill speedup strictly from same-session interleaved ratios in both execution orderings (`FP8-first` and `BF16-first`).

## Verification & Falsifier
- **Op-level quant+GEMM pair benchmark:** Measure `(fused_act_quant + rowwise_fp8_gemm)` end-to-end against BF16 GEMM at target `M` (e.g., `4096`) and confirm `>= 1.3x` on every widened role.
- **Composed parity gate:** Run teacher-forced top-1 parity (plus a corrupted negative control) on the exact combined role+layer mask; reject if parity drops below the BF16 acceptance floor.
- **Dual-order timing:** Run interleaved `AB` and `BA` prefill measurements in the same session to cancel thermal drift (`7825–8637 tok/s` BF16 spread vs `6783–11831 tok/s` FP8 spread observed across cold/warm runs).

## Pitfalls
- **Premature FP8 rejection & zero-row NaN guard:** Unfused activation quantization can hide a `1.8–2.0x` FP8 Tensor Core win behind an apparent `0.75x` slowdown; always clamp $s_i = \max(\text{amax}/448.0, \epsilon)$ to prevent `0/0 = NaN` on zero rows, and never report cross-session laptop thermal noise (`+14%`) above the Amdahl ceiling (`~3.2%` before role widening).
- **Checkpoint-specific outlier masks:** Sensitive layers (e.g., `L15` for `mlp_gate_up`, `L0..11` for `mlp_down`) depend on weights and model topology; re-bisect whenever weights or architecture change.
- **Rowwise vs fused-universal ceiling:** Separate `act_quant + rowwise FP8 GEMM` still trails fully fused all-projection FP8 universal GEMM pipelines (`~0.60–0.68x` of `~16k tok/s` peak prefill).
