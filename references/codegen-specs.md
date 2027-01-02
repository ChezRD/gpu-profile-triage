# CUDA Codegen Specifications (`gpu_diag.py codegen`)

> [!WARNING]
> **Status: Experimental / Under Active Development.**
> `gpu_diag.py codegen` (kernel synthesis, multi-rung bundle generation, requant pipelines, and autotuning) is still in active development and does **not** guarantee satisfactory results, optimality, or production readiness across all ops, codecs, or target GPUs. Treat generated artifacts as experimental drafts and validate correctness, numerical parity, and performance end-to-end on target hardware before relying on them.

Target-SM CUDA kernel synthesizer, multi-rung turnkey bundle compiler, mirrored A/B autotuner, and closed-loop formal verifier (`hygiene` -> `ptxas-matrix` -> `audit --strict-int` -> `sass-verify` -> `faial --mode all --strict-cost` -> `sync-check` -> auto `#pragma nv_mma_throughput` A/B gate -> `bundle-verify` -> `bundle-autotune` -> `codegen-perf-gate`).

Always inspect the live catalog before picking modes:
```bash
python3 "$DIAG" codegen --catalog [--op <op>] [--json]
```

---

## 1. All 9 Hardware Rungs & SM Capability Resolution

SM limits (`max_regs_per_sm`, `max_warps_per_sm`, `max_ctas_per_sm`, `max_smem_per_sm`, `reserved_smem_bytes`, `max_barriers_per_sm`) and ISA features are resolved directly from `config/rungs.toml`, NVIDIA CUDA headers (`cuda_occupancy.h`, `cuda.h`, `cuda_fp8/fp4/bf16.hpp`, `cuda_pipeline_helpers.h`), and live `libcuda.so.1` (zero hardcoded SKU tables).

| Rung (`--rung` / `--rungs`) | Anchor SM | Supported SMs | Primary Engines | SMEM / Warps / Stream-K `merge_divisor` | Key Constraints |
|---|---|---|---|---|---|
| `r0_dp4a` | `sm_61` | `sm_61`, `sm_62` | `dp4a_4row`, `dp4a_tiled_gemm`, `dp4a_flash_prefill` | 96 KiB / 64w / `div=10` | Legacy CUDA 12.4; no Tensor Cores, no `cp.async`. |
| `r0b_volta` | `sm_70` | `sm_70`, `sm_72` | `hmma_884`, `dp4a_4row`, `dp4a_tiled_gemm` | 96 KiB / 64w / `div=10` | Legacy CUDA 12.4; FP16 `HMMA.884` opt-in, no `IMMA`. |
| `r1_turing` | `sm_75` | `sm_75` | `imma_8816_s8`, `imma_8832_s4`, `bmma_88128_xor`, `dp4a` | 64 KiB / 32w / `div=10` | Probe live TC presence (TU116 GTX 16xx -> `dp4a` fallback). |
| `r2_ampere_dc` | `sm_80` | `sm_80` | `imma_16832_s8`, `imma_16864_s4`, `bmma_168256`, `cp.async` | 164 KiB (+1024 B res) / 64w / `div=10` | Datacenter Ampere (`164 KiB` SMEM, `64w`); `BK >= 64`. |
| `r2_ampere` | `sm_86` | `sm_86`, `sm_87`, `sm_88` | `imma_16832_s8`, `imma_16864_s4`, `bmma_168256`, `cp.async` | 100 KiB (+1024 B res) / 48w / `div=10` | Avoid `sm_86` `88..120r @ 256t` dead zone; `BK >= 64`. |
| `r2b_ada` | `sm_89` | `sm_89` | `imma_16832_s8`, `imma_16864_s4`, `bmma_168256`, `qmma_16832` | 100 KiB (+1024 B res) / 48w / `div=10` | Avoid `88..120r @ 256t` dead zone; `QMMA.F16` (`CUDA >= 12.8`). |
| `r3_hopper` | `sm_90a` | `sm_90`, `sm_90a` | `wgmma`, `tma`, `imma_16832_s8`, `bmma_168256_and`, `pdl` | 228 KiB (+1024 B res) / 64w / `div=10` | **NO `IMMA.S4`**, **NO `BMMA.XOR`** (fail-closed). |
| `r4_bw_dc` | `sm_100a` | `sm_100/a`, `sm_103/a`, `sm_107/a` | `tcgen05` (`utcomma_fp4` **2× FP4 priority**, `utcimma`, `s8_tma`), `tma_multicast`, `credux`, `pdl` | 228 KiB (+1024 B res) / 64w / `div=1` | **FP4-first (`proj_fp4_tcgen05`, 16384 vs 8192 MAC/SM/clk FP8/INT8)**; NO `IMMA.S4`, NO `BMMA`; TMEM descriptors. |
| `r5_bw_rtx` | `sm_120a` | `sm_110/a`, `sm_120/a`, `sm_121/a` | `omma_sf_k64` (`nvfp4`/`mxfp4` **2× FP4 priority**), `qmma_16832`, `imma_16832_s8`, `ldsm_mt1616`, `tma`, `pdl` | 100 KiB (+1024 B res) / 48w / `div=10` | **FP4-first (`proj_fp4_omma`, 2048 vs 1024 MAC/SM/clk INT8)**; NO `IMMA.S4`/`BMMA`/`tcgen05`; `dp4a` 0.5× (use `transposed_imma_s8` / `omma_sf` for small-M). |

---

## 2. All 22 Supported Ops & Modes

| `--op` | Selector Flag | Supported Modes / Codecs | Architecture & Output Notes |
|---|---|---|---|
| **`imma`** | `--quant` | **78 formats:** Core SwapAB (`int8`, `int8_g64`, `q8_0p`, `q4_0`, `int4_g128`, `mxfp4`, `mxfp4_s3`, `lut16`, `vq2d_dup8`, `sym64_12b`, `sym64_16b`, `trellis_2b`, `trellis_4b`, `trellis_8b_pair`, `dp4a_tiled_gemm`), Planar (`sp_2to4_s8`, `mxfp6_e2m3_planar`, `mxint8_planar`, `q4_1_planar`, `q2_0_planar`, `nf4_planar`), Modern FP4/FP8 (`nvfp4_k16`, `nvfp4_2limb_f16`, `nvfp4_macro128`, `nvfp4_qmma`, `mxfp8`, `fp8_e4m3_b128`, `fp8_e5m2_b128`), GGUF (`q2_k..q6_k`, `iq4_nl..q1_0_g128`), EXL3/FITQ2/VDict (`exl3_bytesum_2b..6b`, `fq0p5..fq6`, `fitq_t2..t3`, `dict*`, `plain8_g*`, `mxfp4_prmt`) | Classic `sm_75+`, tiled `dp4a` (`sm_61/70`), and 2-CTA/SM SwapAB `sm_80+`. `--out-epilogue plain\|fwht128_out\|resadd\|sqrelu_i8out\|gelu_i8out\|i8_o8\|argmax_partial`. `--io-dtype fp32\|i16_ue8m7\|i8_ue8m7`. Deterministic 2-step `--split-k`, `--d-m-ptr`, `--group-m`, `--anti-licm`, `--mma-throughput auto`. |
| **`imma_s4`** | `--quant` | `w4a4`, `w2a4`, `w158a4`, `w158a8_dual`, `w4a4_keeper` | `IMMA.16864.S4.S4` (`sm_80..sm_89`) and `IMMA.8832.S4` (`sm_75`); **fail-closed on `sm_90a+`**. `--out-epilogue` adds `silu_i8out`. `--io-dtype`, `--split-k`, `--d-m-ptr`, `--anti-licm`, `--mma-throughput auto`. |
| **`gemv`** | `--quant` | **95 formats:** Core (`q8_0`, `q8_0p`, `q4_0`, `mxfp4`, `int8_row`, `int8_g64`, `int4_g128`, `lut16`, `vq2d_dup4`, `sym64_12b`, `sym64_16b`, `mxfp4_s3`, `trellis_*`), Modern (`nvfp4`, `mxfp8`, `fp8_e4m3_b128`, `fp8_e5m2_b128`), GGUF (`q2_k..q1_0_g128`), Extended (`q4_1..sushi_e2m2`), EXL3/FITQ2/VDict | Streaming `M=1` `dp4a` GEMV (`0 BAR.SYNC`, `LDG.E.EF`, return-by-value `DecPair`; 4-row `sm_61` support; Pure-INT `--io-dtype i8_ue8m7`). |
| **`norm_quant`** | `--epilogue` | `rmsnorm_quant`, `rmsnorm_fwht_quant`, `swiglu_quant`, `silu_quant`, `fwht128_quant`, `fwht128_quant_s4`, `kronecker_fwht_quant`, `rhad256_quant`, `rowstats_regcache`, `qknorm_rope_kvstore`, `k5v5_post_rope_reloc`, `conv1d_silu_quant`, `layernorm_quant`, `residual_bias_cast`, **`gated_attn_sigmoid`**, **`mhc_sinkhorn_mix`**, **`attn_res_depth`**, **`mtp_fuse_hidden_embed`** | Fused norm/activation/rotation + `NaN`-safe `REDUX.MAX` INT8/INT4 quant (`0 F2I`), full-ladder KV producer (`qknorm_rope_kvstore`), plus frontier blocks: Qwen3-Next Gated Attention sigmoid gate (`fp32`/`i8_ue8m7`), DeepSeek mHC Sinkhorn-Knopp Birkhoff multi-stream residual (`n <= 8`), Moonshot Block AttnRes depth softmax (`B <= 64`), and DeepSeek MTP dual-RMSNorm concat (`fp32`/`i8_ue8m7`). |
| **`attn_decode`** | `--quant` | `q8_kv`, `k5v5_kv`, `k5v4_kv`, `k4v4_kv`, `k5v5_peel_hi4`, `k4v3_kv`, `k4v2_kv`, `k3v3_kv`, `bmma_1b_screen`, `mla_decode`, `swa_decode`, `softcap_sinks`, **`dsa_sparse_attn`** | Pure-INT GQA/MQA/MHA decode (`0 FP16 KV`, `0 BAR.SYNC`, `D=64..512`), absorbed MLA (`D_c=512 + rope64`), circular SWA ring, Gemma tanh softcap + learned virtual sinks, and DSA register-resident sparse decode over `active_tok_ids`. Supports `--kv-pack`, `--page-tokens`, `--scale-fmt`, `--fast-exp`, `--split-kv`, `--batch-invariant`, `--io-dtype`. |
| **`attn_prefill`** | `--quant` | `flash_i8`, `swa_i8`, `mla_i8`, `flash_s4`, `flash_bidir_varlen`, `flash_state_no_q`, `flash_state_all_q`, `dp4a_flash_prefill` | Pure-INT FlashPrefill (`IMMA.16832.S8`, `IMMA.16864.S4` `flash_s4`, `dp4a_flash_prefill` for `sm_61/70`), SWA, MLA latent, and ragged `cu_seqlens` 3-mode bidirectional varlen attention (VLM + Block-Diffusion). |
| **`attn_verify`** | `--quant` | `q8_verify`, `k5v5_verify`, `k5v4_verify`, `k4v4_verify`, `bmma_prefilter`, `q8_paged_verify`, `k5v5_paged_verify`, `k5v5_peel_hi4_verify`, `k5v4_paged_verify`, `k4v4_paged_verify`, `k4v3_verify`, `k4v2_verify`, `k3v3_verify`, `k5v5_imma_verify`, `retrieve_2stage`, `mla_decode`, `swa_decode`, `softcap_sinks`, **`dsa_indexer`** | Multi-token speculative/tree-masked verify with 100% `attn_decode` KV-ABI parity, 1-Read `IMMA` verify, 2-stage VRAM page retrieval, plus DeepSeek Sparse Attention Lightning Indexer (`dsa_indexer`: 4-lane `uint4` sub-warp `dp4a`, MQA `k_idx` register reuse, exact `O(1)`-state Top-K). |
| **`gdn_ssm`** | `--quant` | `delta_decode`, **`kda_decode`**, `wy_chunk`, `wy_chunk_ozaki2`, `deferred_rollback`, `mamba2_ssd_chunk_scan` | Gated DeltaNet (`delta_decode`), Kimi Delta Attention channel-wise decay + sigmoid gate (`kda_decode`), FP32 & Pure-INT Ozaki-2 WY chunk inversion, non-mutating speculative rollback, and Mamba-2 SSD chunk scan. |
| **`moe_route`** | `--epilogue` | `topk_softmax`, `topk_sigmoid`, `route_dedup_ballot`, **`topk_bias_zero_expert`** | MoE Top-K router (`--top-k 1..8`; softmax, `tanh.approx` sigmoid, 0-SMEM ballot dedup, and DeepSeek aux-loss-free bias + LongCat-Flash Zero-Computation Experts returning `-1` + `out_zero_weight`). |
| **`moe_gemm`** | `--quant` | `resident_grouped`, `cold_stream`, `router_plan_last_cta`, `moe_vram_ring_stream` | Prefix-free grouped MoE IMMA/dp4a, cold `LDG.E.EF` streaming, 4-to-1 last-CTA REDUX router plan, and autonomous 4-slot VRAM MoE staging ring. |
| **`lm_head_screen`** | `--quant` | `q8_cert`, `bitplane_screen` | Certified Q8 exact argmax & FlatK16B 4-bit bit-plane vocabulary pre-screen. |
| **`trellis_dp`** | `--epilogue` | `prmt_fp32`, `vabsdiff4_int` | Warp-tiled Viterbi Trellis DP quantizer (`--states 16\|32\|64`, `--steps 4..64`; `vabsdiff4_int` guarded on `sm_120a`). |
| **`repack`** | `--quant` | `flat_k16b`, `w8a8_g128`, `ozaki2_soa`, `k5v5_split`, `q8_inplace_xpose`, `tile_page4k`, `q4_0_r8`, `q2_x8_block`, `planar_u4_p1..p4`, `planar_scales_u8`, `planar_scales_u16` | Zero-`LDG.U8` on-device weight/KV repacking across all 9 rungs. |
| **`rung_isa`** | `--quant` | `dp4a_4row` (`sm_61+`), `hmma_884` (`sm_70`), `imma_8816_s8` / `imma_8832_s4` / `bmma_88128_xor` (`sm_75`), `bmma_168256_and` (`sm_80..89`), `transposed_imma_s8` (`sm_80+`), `wgmma_fp8_ws` / `wgmma_s8_tma` (`sm_90a`), `tcgen05_utcimma` / `tcgen05_utcomma_fp4` / `tcgen05_s8_tma` (`sm_100a`), `omma_sf_nvfp4` / `omma_sf_mxfp4` (`sm_120a`) | Native per-rung ISA engines (`sass-verify` enforced during `--verify`). Supports `--experimental-capmerc-e0m3` on `omma_sf_nvfp4` (`sm_120a/121a`) and `--mma-throughput auto`. |
| **`train_bwd`** | `--quant` | `ozaki2_crt_gemm`, `ozaki3_gemm`, `fp8_bwd_2lvl`, `rmsnorm_bwd`, `rope_bwd`, `swiglu_bwd`, `sqrelu_bwd`, `cross_entropy_bwd`, `flash_attn_bwd`, `gdn_bwd`, `trit5_bwd_dx`, `lora_fused_gemm`, `conv1d_bwd`, `embed_bwd` | Pure-INT Ozaki-2/3 CRT GEMM, FlashAttention-2 Ozaki-2 backward, GDN WY backward, 5-trit SWAR `dX`, fused LoRA IMMA, FP8 2-level backward, and elementwise/CE/Embed VJPs. |
| **`train_opt`** | `--quant` | `adamw_fused`, `lion_fused`, `adamw_8bit_ue8m7`, `adamw_q7_24`, `grad_norm_clip` | Fused `float4` AdamW/Lion, block-32 8-bit UE8M7 SR AdamW, Pure-INT `Q7.24` AdamW + `TrainBatchCtl` PCG batch prep, and deterministic 2-step `redux.sync` grad-norm clip. |
| **`sublayer_l2`** | `--quant` | `cuda_graph_while`, `gate_up_act_i8out`, `down_resadd_norm`, `ring_poll_ctrl`, `ring_commit_ctrl` | L2 device-autonomy & sublayer megakernels + lock-free SPSC CPU<->GPU command/response ring controllers (`cg_ring_abi.h`). |
| **`embed`** | `--quant` | `embed_quant_lookup`, `embed_lookup`, **`engram_lookup_gate`** | Quantized embedding lookup (`q8_0`/`q4_k`/`q6_k`/`fp16` -> `fp32`/`i16_ue8m7`/`i8_ue8m7`), plus DeepSeek Engram `O(1)` multi-head N-gram hash lookup + RMSNorm context sigmoid gate. |
| **`sample`** | `--quant` | `sample_topkp_minp`, `gpu_sample`, **`diffusion_unmask_step`** | 0-D2H GPU Top-K/Top-P/Min-P + Philox sampler with optional `LogitRectifier`, plus 0-D2H Block-Diffusion parallel confidence unmasking (`L_blk <= 128`). |
| **`spec_ctrl`** | `--quant` | `spec_accept_reject` | 0-host-sync GPU speculative accept/reject controller (`d_m_ptr`, KV pos, GDN rollback + 4 unrolled-graph safety invariants). |
| **`vision`** | `--quant` | `patch_embed_conv`, `mrope_2d`, `spatial_merge` | Ragged `grid_thw` + `cu_seqlens` Conv2D/3D patchify embed, 2D/3D M-RoPE, and spatial pixel merge. |
| **`collective`** | `--quant` | `allreduce_1shot_2shot`, `moe_alltoall` | Deterministic 1-shot/2-shot All-Reduce (posted-write epoch fences) and pull-gather MoE All-to-All (`0 ATOM/RED`). |

---

## 3. CLI Knobs, Profiles, Model Traits & Turnkey Bundle Lifecycle

### Wave Balancing & Geometry
- `--sm <arch>` / `--rung <r0_dp4a..r5_bw_rtx>` / `--rungs all|<csv>`: target single SM, single rung, or multi-rung fatbin bundle across all 9 rungs (`sm_61..sm_121a`).
- `--variants 1|regime|<N>`: emit single best offline candidate (`1`), orthogonal multi-variant regime basis (`regime`, up to 6 variants per role for live `bundle-autotune`), or explicit top-`N`.
- `--sm-count <N>`, `--l2-mb <MiB>`, `--vram-gb <GiB>`: override live `libcuda.so.1` geometry for wave quantization, L2-bounded `GROUP_M`, and workspace sizing.
- `-M` / `-N` / `-K`, `--head-dim 64|128|256|512`, `--batch-size <B>`, `--n-q-heads <H_q>`, `--n-kv-heads <H_kv>`, `--top-k <1..8>`, `--states <16|32|64>`, `--steps <4..64>`.
- `--split-kv off|auto|<1..64>`, `--split-size <tok>`, `--batch-invariant`, `--part-dtype fp32|i16_ue8m7|q15_16`: deterministic 2-stage Split-KV (`0 ATOM/RED`, `6/5` makespan gate).
- `--split-k off|auto|<1..10>`, `--d-m-ptr`, `--group-m <1..32>`: deterministic 2-step Split-K (`0 ATOM/RED`), device-side active-row pointer, L2 CTA swizzle strip height.

### Precision, Residual I/O & Compiler Knobs
- `--io-dtype fp32|i16_ue8m7|i8_ue8m7`: FP32 (`4 B/el`), Pure-INT 15-bit (`2.016 B/el`, `0 F2I/I2F`), or Pure-INT 7-bit (`1.016 B/el`).
- `--kv-pack planar|paged_4k`, `--page-tokens 4|8|16|32|64|128`, `--scale-fmt ue8m7|ue5m3|f16|e8m0`, `--fast-exp hw_ex2|cody_waite`.
- `--anti-licm`: enables `pin_reg_anti_hoist` barrier on SwapAB `imma`/`imma_s4` kernels.
- `--mma-throughput auto|on|off`: version-guarded CUDA 13.x+ `#pragma nv_mma_throughput` A/B probe (`auto` on MMA ops, `off` on non-MMA/hybrid ops; auto-rejects spilling codecs `REJECTED_SPILL`).
- `--max-regs <N>`, `--threads <N>`, `--max-smem-kb <F>`, `--min-ctas <N>`, `--max-candidates <N>`, `--no-verify`.

### Turnkey Profiles (`--profile`) & Model Traits (`--model-traits`)
All 12 profiles (configured in `config/profiles_and_perf.toml`):
- Inference: `llm_dense`, `llm_speculative`, `llm_mla`, `llm_hybrid_gdn`, `llm_moe`, **`llm_frontier`**, **`llm_diffusion`**, `vlm`, `autonomous_ring`
- Training, Repack & Requant: `train_full`, `repack`, **`requant`**

All 12 `--model-traits` keys & supported values:
- `act`: `swiglu` (default) | `sqrelu` | `geglu` | `silu`
- `attn`: `gqa` (default) | `mha` | `mqa` | `mla` | `swa` | `qsa` | **`dsa`** | **`gated_gqa`**
- `recur`: `none` (default) | `gdn` | **`kda`** | `ssm2` | `rwkv`
- `moe`: `none` (default) | `dense_topk` | `shared_plus_topk` | `cold_offload` | **`zero_expert`**
- `rot`: `none` (default) | `fwht128` | `kronecker_fwht`
- `norm`: `rmsnorm` (default) | `layernorm` | `qk_norm`
- `resid`: `i8_ue8m7` (default) | `i16_ue8m7` | `fp32` | `bf16`
- `resid_arch`: `standard` (default) | **`mhc`** | **`attn_res`**
- `memory`: `none` (default) | **`engram`**
- `decode_mode`: `ar` (default) | **`mtp`** | **`diffusion`**
- `weight_quant`: `int4_g128` (default) | `int8` | `q8_0` | `q8_0p` | `q4_0` | `mxfp4` | `nvfp4` | `mxfp8` | `fp8_e4m3_b128` | `fp8_e5m2_b128` | `q4_k..q3_k` | `iq4_nl` | `iq4_xs` | `tq1_0` | `tq2_0` | `ptq1_0` | `q1_0_g128` | `exl3_bytesum_4b` | `fq4` | `dict2d`
- `kv_codec`: `k5v5_kv` (default) | `q8_kv` | `k5v4_kv` | `k4v4_kv` | `k5v5_peel_hi4` | `k4v3_kv` | `k4v2_kv` | `k3v3_kv`

### Full-Cycle Bundle Commands
- `codegen --rungs all --profile <prof> --variants regime --emit-bundle <dir> [--emit-py-demo]`: emits per-rung `.cu` variants, CMakeLists, pure C11/C++20 `common/{cg_bundle_api.h,cg_runtime_loader.h,cg_pipeline_api.h,cg_ring_abi.h,dispatch.hpp}`, C11 executors (`cg_exec_dense_layer`, `cg_exec_frontier_layer`, `cg_exec_diffusion_block_step`, etc.), and `bundle_manifest.json`.
- `bundle-build <dir> --rung <rung>`: builds `libcg_kernels`, `cg_fatbins`, and C11 `-Werror` runtime targets.
- `bundle-verify <dir> --check-fatbins --rung <rung> --profile <prof>`: verifies SHA-256 ABI contracts, KV producer/consumer coherence, regime diversity, ISA tags, and compiled fatbin symbols.
- `bundle-autotune <dir> --rung <rung> --rounds 2 -M <M> -N <N> -K <K>`: runs mirrored `AB..F / F..BA` live GPU timing across all orthogonal variants per role and writes `table_sha256`-keyed `autotune_cache.json`.
- `codegen-perf-gate --mode offline|live|all [--validate-predictor] [--ncu] [--baseline <json>]`: audits all 9 rungs offline via `nvdisasm -bbcfg` roofline pipe model AND live silicon SOL%, FP64 parity, `--plant-fault`, and 4× `compute-sanitizer` across all profiles (including all 10 frontier/diffusion roles).
- `codegen-lint --full`: fail-closed self-integrity linter enforcing TOML SSoT referential integrity, 100% kernel/bench/codec wiring closure, 0 template clones (`jscpd`), canonical naming, and multi-variant regime diversity.

---

## 4. Closed-Loop Verification Pipeline (`--verify`, default ON)

Every candidate Policy synthesized by `codegen` passes 6 fail-closed gates before acceptance:
1. **`hygiene --strict`**: LOC ceilings, pure ASCII, zero `#if __CUDA_ARCH__` (except `#pragma nv_mma_throughput`-only guards), static bans, SYNC-01..12, Pure-INT FP gate, `dead_helper_count == 0`, `jscpd` clones `== 0`, compiler name-hack check.
2. **`ptxas-matrix`**: target SM compilation with `0 B STACK`, `0` spills, `0` `STL/LDL`, `0` real `OUTLINED_CALL`, `0` warnings, occupancy-cliff detection.
3. **`audit --strict-int`**: `cuobjdump` resource + SASS pipe audit (`0` `IMAD.WIDE/HI` arithmetic warnings, `0` byte-wide SMEM, `0` Pure-INT violations).
4. **`sass-verify`**: declarative hardware opcode proof on `rung_isa`, `sm_75` `imma_s4`, `flash_s4`, and `ozaki3_gemm`.
5. **`faial --mode all --strict-cost`**: formal DRF + exact SMEM bank-conflict (`bc_max == 0`) + global coalescing (`ua`) proof.
6. **`sync-check`** (when barriers/collectives present) + **`#pragma nv_mma_throughput` A/B probe** (`auto` mode on MMA ops).

---

## 5. Canonical Examples

```bash
# 1. Turnkey 9-rung Frontier LLM bundle (Gated Attn + KDA + DSA + Zero-Expert MoE + mHC + Block AttnRes + Engram + MTP)
python3 "$DIAG" codegen --rungs all --profile llm_frontier --variants regime --emit-bundle ./frontier_bundle
python3 "$DIAG" bundle-build ./frontier_bundle --rung r2b_ada
python3 "$DIAG" bundle-verify ./frontier_bundle --check-fatbins --rung r2b_ada --profile llm_frontier
python3 "$DIAG" bundle-autotune ./frontier_bundle --rung r2b_ada --rounds 2 -M 64 -N 4096 -K 4096

# 2. Block-Diffusion LM bundle (bidirectional varlen attention + 0-D2H parallel confidence unmasking)
python3 "$DIAG" codegen --rungs all --profile llm_diffusion --variants regime --emit-bundle ./diff_bundle

# 3. Standalone verified DSA Lightning Indexer + CPU FP64 parity/benchmark harness
python3 "$DIAG" codegen --op attn_verify --sm sm_89 --quant dsa_indexer -o k_dsa_idx.cu --emit-bench bench_dsa_idx.cu

# 4. Deterministic batch-invariant Split-KV Paged-4K K5V4 decode attention (D=128, hw_ex2)
python3 "$DIAG" codegen --op attn_decode --sm sm_89 --quant k5v4_kv --kv-pack paged_4k \
  --page-tokens 32 --scale-fmt ue8m7 --fast-exp hw_ex2 --split-kv auto --batch-invariant -o k_attn.cu

# 5. Full 9-rung offline roofline + live calibrated SOL%/parity/sanitizer gate
python3 "$DIAG" codegen-perf-gate --mode all --full --validate-predictor
```
