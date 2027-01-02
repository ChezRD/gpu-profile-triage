# GPU Profile Triage — KB Domain Directory

Total recipes: **486** organized into **11** canonical domains (SSoT: `config/kb_domains.toml`, regenerated via `python3 scripts/gpu_diag.py kb-reindex`).

| domain | recipes | backends | directory | index | focus |
|---|---:|---|---|---|---|
| `metal` | 102 | metal | `references/recipes-metal/` | [metal.md](metal.md) | Apple Silicon Metal GPU, unified memory, SIMDgroup, and ANE/NPU recipes. |
| `intel-xe` | 52 | sycl, vulkan | `references/recipes/intel-xe/` | [intel-xe.md](intel-xe.md) | Intel Arc Alchemist/Battlemage XMX (dpas/dpasw), XVE ALU, SLM, GRF, SLPC clocks, CCS0/BCS0, and unitrace/VTune recipes. |
| `x86-cpu` | 3 | cpu | `references/recipes/x86-cpu/` | [x86-cpu.md](x86-cpu.md) | Silicon-verified C/C++ and OpenCL CPU AVX2/AVX-512/VNNI/BF16 microarchitecture rules, double-pumped execution pipes, compiler auto-vectorization quirks, and BMI2/gather/subnormal traps. |
| `attention-kv` | 58 | any, cuda, metal, sycl, vulkan | `references/recipes/attention-kv/` | [attention-kv.md](attention-kv.md) | FlashAttention prefill, decode/verify attention, Split-KV, MLA, SWA, sparse attention, KV quantization, paging, and KV offload. |
| `ssm-recurrent` | 11 | cuda | `references/recipes/ssm-recurrent/` | [ssm-recurrent.md](ssm-recurrent.md) | Gated DeltaNet (GDN), WY triangular solves, Mamba/SSM, Conv1D fusion, and Ozaki recurrent state compression. |
| `moe-distributed` | 15 | any, cuda | `references/recipes/moe-distributed/` | [moe-distributed.md](moe-distributed.md) | MoE expert routing/grouped-GEMM, PCIe/CPU/NVMe expert streaming, expert budgeting, and multi-GPU TP/EP/PP/P2P collectives. |
| `speculative-decode` | 14 | any, cuda | `references/recipes/speculative-decode/` | [speculative-decode.md](speculative-decode.md) | Multi-Token Prediction (MTP), speculative draft/verify trees, rollback parity, acceptance ceilings, and block-diffusion drafting. |
| `gemm-quant` | 86 | any, cuda, metal | `references/recipes/gemm-quant/` | [gemm-quant.md](gemm-quant.md) | IMMA/HMMA/QMMA/OMMA/WGMMA/TCGen05/BMMA/dp4a projections, Ozaki-2/3 CRT, NVFP4/MXFP4/FP8/INT4/GGUF/EXL3/FITQ2/VQ/Trellis kernels. |
| `epilogue-norm-math` | 32 | cuda, metal | `references/recipes/epilogue-norm-math/` | [epilogue-norm-math.md](epilogue-norm-math.md) | RMSNorm/LayerNorm, FWHT/Kronecker rotations, RoPE, SwiGLU/SiLU/GeGLU fusion, SFU/MUFU transcendental offloading, embeddings, and pointwise ops. |
| `cuda-microarch` | 44 | cpu, cuda | `references/recipes/cuda-microarch/` | [cuda-microarch.md](cuda-microarch.md) | SMEM bank conflicts & XOR swizzle, register spills, occupancy staircases, PTX memory model & barriers, warp specialization, unroll, and SM80-SM120 ISA traps. |
| `pipeline-autonomy` | 69 | any, cuda, metal | `references/recipes/pipeline-autonomy/` | [pipeline-autonomy.md](pipeline-autonomy.md) | CUDA Graph Conditional WHILE/IF autonomy, persistent rings, host-sync/DMA overlap, quiet-box measurement methodology, parity gates, and VLM streaming. |

## Quick CLI Queries
```bash
python3 scripts/gpu_diag.py recipes --list-domains
python3 scripts/gpu_diag.py recipes --domain intel-xe --backend all
python3 scripts/gpu_diag.py recipes --domain attention-kv --search "split-kv"
python3 scripts/gpu_diag.py kb-reindex --check
```
