---
name: gpu-profile-triage
description: Exhaustive, zero-guessing GPU & SIMD kernel performance diagnosis and regression-gated optimization across NVIDIA CUDA (nsys, ncu, cuobjdump, ptxas-matrix, Faial DRF/BC/UA, compute-sanitizer), Intel Arc/Xe (OpenCL/SYCL/Vulkan via unitrace, VTune, ocloc-matrix, xe-faial, xe-sync-check, GTPin, Oclgrind/DeviceSanitizer), and Intel/AMD x86_64 CPU SIMD (AVX2, double-pumped/native AVX-512, VNNI, BF16 via opencl-aot, clang++/g++, objdump, llvm-mca) through the unified TOML-driven `gpu_diag.py` toolchain. Use before optimizing any CUDA, OpenCL/SYCL/Xe, or x86 SIMD kernel, analyzing profiler traces, hunting idle gaps or memory/compute bottlenecks, or auditing ISA/spills/coherence. Do not use for plain business logic, HTTP/GUI code, or non-SIMD general Rust/C++ code.
---

# GPU & SIMD Profile Triage — Unified Verification Toolchain (CUDA · Intel Xe · x86_64)

**Invariant:** Never guess from partial profiler tables, never hand-roll fragile `ncu`/`nsys`/`ocloc`/`faial`/`ptxas`/`sanitizer`/`llvm-mca` bash loops when a first-class `gpu_diag.py` command exists, and never edit hot kernel sources (`.cu`/`.cuh`/`.cl`/`.sycl`/`.cpp`) before **100%** of findings (`F001..F0NN`) pass `check-coverage`.
All `gpu_diag.py` commands print a **compact digest by default** and keep every platform/rule/path/threshold in `config/*.toml` (100% TOML SSoT); pass `--full` (or `show <file> --full [--kernel <re>]`) when drilling into details.

```bash
DIAG="<path-to-gpu-profile-triage>/scripts/gpu_diag.py"
```

---

## Mandatory 4-Step Loop (Zero Ad-Hoc Boilerplate)

### Step 0 — Quiet Box, Clocks, Toolchain & Scaling Floor
```bash
python3 "$DIAG" env-check
python3 "$DIAG" docker status               # optional pre-warm: `docker ensure faial cuda-legacy`; cleanup: `docker down` / `docker prune`
python3 "$DIAG" cost-fit --nsys 4=/tmp/d4k.json 16=/tmp/d16k.json 64=/tmp/d64k.json --x-name ctx_k --short-prompt-long-decode /tmp/d_short_16k.json --decode-pos 16
```
- **Optional fast CUDA AST (`uv`, zero host `PATH` mutation):** install `tree-sitter` + `tree-sitter-cuda` into a project venv (`uv pip install tree-sitter tree-sitter-cuda`) or run ephemerally via `uv run --with tree-sitter --with tree-sitter-cuda python3 "$DIAG" ...` (and `scripts/run_tests.py`); `cuda_ast` auto-uses them in-process before host `tree-sitter` CLI / Docker (opt-out: `GPU_TRIAGE_TREE_SITTER_NO_PY=1`).
- `cost-fit` fails closed (`exit 1`, `SWEEP_NO_OP_SUSPECT`) if all traces have identical kernel launches/grids and flat timing (catches ignored CLI sweep flags like `--T`).
- **Prompt-length != Decode-context gate:** Always pair long-prompt sweeps with a short-prompt (`N_TOK <= 256`) + long-decode (`pos >= 16K`) trace via `--short-prompt-long-decode <diag.json>` to catch hardcoded `N_TOK` guards that skip BMMA-KV (`PROMPT_LEN_HARDCODE_BMMA_SKIP`) or collapse `n_splits`/graph buckets (`PROMPT_LEN_HARDCODE_SPLITS_COLLAPSE`).
- Verify fast-path activation on every run (no silent graph/drafter/DMA fallbacks; for cold DMA/offload ring benches assert `h2d_calls > 0`).

### Step 1 — Deterministic Capture, Micro-Arch, Audit & One-Shot Triage
Never scrape `diag_*.json` with ad-hoc `json.load()` — use `show` or the built-in subcommands:
```bash
# 1a. Timeline capture (automatic gpu_lock, clock lock/unlock, LC_ALL=C, --cuda-graph-trace=node|graph, fresh-process --best-of N + bimodality/--max-cv gate):
#     Note: `--cuda-graph-trace=node` exposes inner graph kernels for attribution but inflates host `cudaGraphLaunch` (~9.7x) & GPU time (+27.5% on 200-node graphs); use `--cuda-graph-trace=graph` (or unprofiled CUDA events) for true wall-time comparisons!
python3 "$DIAG" nsys-capture -o /tmp/nsys_run --json-out /tmp/diag_nsys.json --clocks <SM_MHZ> --best-of 3 --max-cv 3.0 [--auto-decode|--after-kernel <re>] [--rounds <N>] -- <cmd>

# 1b. Multi-kernel NCU capture (auto-selects top hot NSYS kernels to >=75% cov, auto-translates C++ `<128, true>`, locks GPU+clocks, auto-merges JSON):
python3 "$DIAG" ncu-capture -o /tmp/ncu_batch --from-nsys /tmp/diag_nsys.json --top 8 --clocks <SM_MHZ> --json-out /tmp/diag_ncu.json -- <cmd>
# Or single/explicit kernels (repeatable -k; forwards --launch-skip-before-match, --target-processes all, repeatable --extra/--extra-ncu-arg):
python3 "$DIAG" ncu-capture -o /tmp/ncu_k -k 'k_name<128, 2, true>' -c 1 [--launch-skip-before-match 4] [--target-processes all] [--extra=--cache-control=none] -- <cmd>
# Extract raw metrics from an existing .ncu-repz without raw `ncu --import --page raw --csv`:
python3 "$DIAG" ncu /tmp/ncu_k.ncu-repz --raw-metrics bank_conflicts,shared_ld

# 1c. Per-line SASS bank conflicts (L1 Conflicts Shared N-Way, never drops samples==0!), warp stalls, single-kernel SASS/resource inspector, and declarative SASS signature proof:
python3 "$DIAG" sass-conflicts /tmp/ncu_batch/*.ncu-rep* --top 10
python3 "$DIAG" sass-stalls    /tmp/ncu_batch/*.ncu-rep* --top 5
python3 "$DIAG" sass-inspect   <exe_or_cubin> --kernel <re> [--grep "IMMA|LDS|STS|MUFU"] [--context 2] [--resources-only]
python3 "$DIAG" sass-verify    <exe_or_cubin> --expect aligned_vec_copy imma_s8 [--kernel <re>]   # fail-closed required + forbidden SASS gate

# 1d. Binary spills (STACK==0), Pure-INT global+SMEM FP gate, SASS IMAD.WIDE/HI + MUFU + divergent LDC[R*] + half-zero IMMA.16832 audit, & source hygiene + jscpd clone gate (all auto-surface ANTI+WIN KB pairs):
python3 "$DIAG" audit --binary <exe> --src-dir <src...> --strict-int [--ban-regex "fp16out|EP_HALF"] --out /tmp/diag_audit.json
# Exit codes: 0=clean, 1=hard Pure-INT/spill/ban fail, 2=SASS IMAD/MUFU/SMEM-byte/LDC[R*]/half-zero-IMMA warnings (do NOT ignore; `--allow-warnings` only after NCU/manifest proof).
python3 "$DIAG" hygiene <src...> --strict   # LOC, ASCII, __CUDA_ARCH__ (exempt only for #pragma nv_mma_throughput-only guards), static bans, SYNC-01..18 / MEM-03..06 / CTX-01..04 guards (incl. cross-context shared mutable state, short-lock mapped flags, graph-captured leases, default-stream hazards, early-clobber & sm_90 PDL const __restrict__), Pure-INT FP, dup #includes, kernel zoo, launch magic, dead __device__/inline helpers (`dead_helper_count==0`), & jscpd clones (`--min-dup-lines 6 --min-dup-tokens 50`)
# Naming Convention (ADVISORY ONLY — never blocks `--strict`; ask the user before renaming existing files/kernels!):
#   Dirs:    `arch/` (`arch_common.cuh`, `arch_ops.cuh`, `r<N>[a-z]?_<arch>_ops.cuh`), `rungs/` (`r<N>[a-z]?_<arch>.cu`), `<op_domain>/` (`attn/`, `gemm/`, `ssm/`, `epilogue/`, `gather/`, `core/`)
#   Kernels: `k_[<rung>_]<op_domain>_<stage>[_<variant>]` (lowercase snake_case; keeps `nsys`/`ncu`/`advise` op matchers & KB checklists 100% deterministic; opt-out per file/kernel via `// NAMING_SCHEME_OK(reason=...)`).
python3 "$DIAG" sync-check <target.cu|.cuh> [-I "$SRC"] [--instantiate 'ns::k_foo<...>(...)'] [--strict-warp]   # Clang + LLVM UniformityAnalysis static CTA barrier-divergence & early-return gate

# 1e. One-shot triage bundle (generates diag_manifest.json + diag_headroom.json + diag_advice.json + diag_response.json, auto-binds op-level 1 WIN + 1 ANTI KB checklists for top-8 hot ops, surfaces top 2 KB recipes & flags prior LOSE hypotheses; never bypass KB recipes with `--read-recipes 0`):
python3 "$DIAG" triage --nsys /tmp/diag_nsys.json --ncu /tmp/diag_ncu.json --audit /tmp/diag_audit.json \
  --out-dir /tmp/triage [--bytes-per-round <GB> --bw-gb-s <BW>] [--ledger /tmp/hyp_ledger.jsonl] [--read-recipes 3]
```
*(Inspect any JSON with `show <file.json> [--full] [--kernel <re>] [--json --fields a,b.c]` — never ad-hoc `json.load()`; full-text BM25 recipe search: `recipes --list-domains` / `recipes --domain <domain> --search "<free text>" [--top|--limit N]` / `recipes --read|--id <slug>`; MoE cache ceiling sim: `route-sim <trace.jsonl|--demo skewed> --fraction 0.5`; KB integrity & domain reindex: `kb-lint` / `kb-reindex --check`.)*

### Step 2 — 100% Coverage Before First Edit
```bash
# Optionally re-scaffold dispositions from an existing manifest: `python3 "$DIAG" scaffold-response /tmp/triage/diag_manifest.json --out /tmp/triage/diag_response.json`
python3 "$DIAG" check-coverage /tmp/triage/diag_manifest.json /tmp/triage/diag_response.json --headroom /tmp/triage/diag_headroom.json --out /tmp/triage/diag_coverage.json
```
`check-coverage` fails closed on:
- `PROVEN_FLOOR` stamped onto open microarch/autonomy/spill/FP/SFU defects (`UNCOALESCED_GLOBAL_LD`, `PARTIAL_SECTOR_GLOBAL_LD`, `SPARSE_GLOBAL_ST`, `SMEM_BANK_CONFLICTS`, `SM_STARVED`, `BARRIER_BOUND`, `MIO_THROTTLED`, `AUDIT_SFU_MUFU_OFFLOAD`, `NSYS_TINY_GRID_GLUE_STORM`, `AUDIT_*`) or missing numeric `floor_formula`; bare/DRAM-only `ACCEPT_TRADEOFF` on hot `AUDIT_SFU_MUFU_OFFLOAD` (`>=1 ms`) without numeric `xu_pipe`/stall/ablation proof (also enforced in `proof-packet`).
- **Excessive or bogus `ACCEPT_TRADEOFF` rubber-stamping:** unconditionally rejected on hard/measurement defects (`AUDIT_SPILL`, `AUDIT_BANNED`, `AUDIT_HOST_POLLING_LOOP`, `AUDIT_CROSS_CTX_SHARED_STATE`, `NSYS_GPU_AUTONOMY`, `NSYS_HIGH_RUN_VARIANCE`, `NSYS_BIMODAL_REGIME_DETECTED`, `NSYS_CV_GATE_FAILED`, `NSYS_ALLOC_IN_HOT_WINDOW`, `NSYS_TINY_GRID_GLUE_STORM >=2ms`, `NSYS_GPU_IDLE >=5ms`); rejects bogus pointer-arithmetic excuses on `AUDIT_IMAD_WIDE_HI` (`imad_ptr` is already excluded); rejects DRAM-only excuses on hot `AUDIT_SFU_MUFU_OFFLOAD` without `xu_pipe`/stall/ablation proof; rejects `>=3` HIGH `ACCEPT_TRADEOFF` exceeding HIGH `FIX_NOW` or discarding `>50%` of HIGH ms (even under `PIVOT`).
- **Stale profiles:** any audited `.cu`/`.cuh` modified after `nsys`/`ncu`/`audit` capture (`STALE PROFILE`).

### Step 3 — Top-Down Execution & Unified Fail-Closed Verification Gates
Fix top-down by descending `loss_ms` after `check-coverage == 0` (always edit `.cu`/`.cuh` via `edit_file`/`write_file`, never via bash/python):
1. **GPU Autonomy first:** `0 H2D`, `0..1 D2H`, `<=2%` idle, `0` hot-window `cudaMalloc`/host syncs (`CUDA Graph WHILE` / persistent GPU ring).
2. **Pure-INT (Global + SMEM) + Silicon-Calibrated SASS Pipe & SMEM Bank-Conflict Budget:**
   - **Real physics (`sm_89 @ 2535 MHz`):** `IMMA.S8` (`174.7T`) / `IMMA.S4` (`349.4T`) / `dp4a` (`43.2T`) beat FP Tensor/SIMT `2.3–8.0×`, and `1 B` `int8` beats `4 B` `float`/`int32` by `4.4–6.5×` DRAM & `5.3×` SMEM occupancy (`5` vs `1 CTA/SM`). Conversely, scalar `FFMA`/`FADD` (`1.0–1.2 cyc`, `18.7T`) is the **fastest scalar pipe** (`IMAD32 = 2.0c`, `FMNMX/IMNMX = 2.0c`, `I2FP = 2.0c`, `IMAD.WIDE/HI = 4.0c`, scalar **`F2I = 8.0c` on `VQ_MUFU`** — replace with `+12582912.0f` magic-bias + `cvt.pack.sat.s8` for `2.08×` faster quant!).
   - **Hard bans (`exit 1`):** `0` mutable 2D `float*`/`half*` intermediate buffers (KV, GEMM/FFN/QKV, activations), `0` `__shared__` FP16/BF16/FP64 or unannotated 2D/large (`>=256`-elem) `__shared__ float` tiles, **`0` `FP_BITCAST_STORAGE_SMUGGLING`** (NEVER smuggle float bits into `int32_t*` / `__shared__ int32_t[]` via `__float_as_int` — `0`-diff identical SASS, `0 B` saved, `64.5×` slower on `atomicCAS`!), and `0` proven SMEM bank conflicts (`faial --mode bc` / `sass-conflicts`).
   - **Honest FP32 boundaries & byte-wide SMEM protection:** Small 1D partials/metadata/atomics (`d_part_ml`, `d_lse`, `d_loss`, `d_atomic_*`) and `__shared__ float[<=256]` are allowed directly; unavoidable global `float*` (e.g. FP32 residual where `int32` Q16 is also `4 B` with `+4` regs & worse range) use `// FP32_BOUNDARY(reason=residual_fp32|split_partial|atomic_accum|training_state|host_boundary, proof=<numeric >=20 chars>)` (on global `double*`, `FP32_BOUNDARY` is permitted strictly for `reason=atomic_accum|host_boundary`; `half*`/`bf16*` and `__shared__ double` stay forbidden); unavoidable static FP32 SMEM tiles use `// OZAKI_FP32_BOUNDARY(reason=tri_solve|ozaki_accum|wy_recurrence, proof=<numeric >=20 chars>)`. When shrinking SMEM to `int8_t`, pack `4× int8` (`LDS.32`) or `16× int8` (`LDS.128`/`LDSM`) with XOR swizzle or `+4B`/`+16B` pad (`0` `LDS.S8`/`STS.U8`, `audit` `EXIT 2` on `AUDIT_SMEM_BYTE_WIDE_ACCESS`; proven regressions/cold repacks use `// SMEM_BYTE_WIDE_OK(reason=ablation_regression|cold_repack|subbyte_scatter|warp_broadcast_zero_bc, proof=<numeric >=20 chars>)`). For 1D in-register scalar math, keep native `FFMA` unless $\Delta C = 1.0\Delta\text{FFMA} + 2.0\Delta\text{INT32/FMNMX/I2FP} + 4.0\Delta\text{IMAD.W/H} + 8.0\Delta\text{F2I/MUFU} < 0$; replace `/3` with `(x*171)>>9`; never add `BAR.SYNC` to save `<=4× MUFU`.
3. **Unified Static Formal Proof (`faial`) — auto-folds C++ `constexpr` template constants, models 16B/8B `uint4`/`uint2` SMEM quarter/half-warps, detects exact BC & global UA over-fetch, and fails closed on `kernels: []` and ANY `WARNING:`:**
   ```bash
   python3 "$DIAG" faial <target.cu|.cuh> --mode all -b 128 [-I "$SRC"] [--instantiate 'ns::k_foo<128, true>(const int*, int*)'] [--strict-cost]
   ```
   - Exit codes: `0`=clean (or `--allow-cost-warnings` after NCU proof), `1`=hard DRF race/rejected/parse/param-warning or `--strict-cost` violation, `2`=`EXIT 2 [FAIAL_COST_WARNINGS]` on proven exact `BC > 0` (`FAIAL_COST_BC_NONZERO`) or `>=2.0×` global over-fetch (`FAIAL_COST_UA_UNCOALESCED`) — do NOT ignore!
   - Automatically builds patched `gpu-triage-faial:2024.08` (from pinned `chezrd/faial` `gpu-profile-triage` + CUDA 12.x/13.x shims) on first use, reuses a single warm TTL container (`docker exec -i`, zero leftover trash), folds `Policy::k*`/`MmaTileCaps::k*` in `cu-to-json --print-id` JSON AST (zero Z3 hangs, zero `-p` `RC=125` crashes, **never** `--assume-in-bounds`), evaluates `8B`/`16B` (`uint2`/`uint4`) SMEM natively in hardware half/quarter-warp wavefronts (`16×2`/`8×4` banks), solves bitwise (`&`/`^`/`|`/`<<`/`>>`) & read-bounded loop ranges without `Unsupported loop range` / `Not_implemented`, passes `--ignore-warp-ops`/`--opaque-calls=skip-without-arrays` natively to `faial-cost`, allows read-only indirect descriptor pointers (`--allow-ro-indirect-ptrs`, still rejecting writes/atomics fail-closed), and isolates `--kernel` in JSON.
   - For double-buffered loops, compute buffer slot from the loop counter (`cur = step & 1; nxt = cur ^ 1;`) instead of loop-carried mutable `cur = nxt` (which causes `[CIDD]` over-approx). Only if `faial --mode ua` hits `Not_implemented("&")` / `Unsupported loop range` after clean `drf`, back it up with `sass-conflicts` + `sanitize` (`0 errors`).
4. **Unified Cross-Rung `ptxas` + All-4 `compute-sanitizer` + Multi-Context `diff` + Causal Ablation & Proof Packet (strictly AFTER the final edit!):**
   ```bash
   python3 "$DIAG" ptxas-matrix <target.cu> --archs sm_61,sm_70,sm_75,sm_80,sm_86,sm_89,sm_90a,sm_100a,sm_120a [-I "$SRC"] [--max-regs 128]
   python3 "$DIAG" sanitize [--tools memcheck,synccheck --launch-timeout 10 --timeout 60] -- <test_binary> [args...]   # default: all 4 tools (memcheck + initcheck[global+shared!] + racecheck[all, fails on warnings>0] + synccheck)
   python3 "$DIAG" diff --matrix 4K=/tmp/b4k.json:/tmp/a4k.json 16K=/tmp/b16k.json:/tmp/a16k.json 64K=/tmp/b64k.json:/tmp/a64k.json --max-regress-pct 3.0
   python3 "$DIAG" ablate --champion "<cmd>" --variant no_opt="<cmd>" --clocks <SM_MHZ> --iters 5 --strict
   python3 "$DIAG" ledger add --file /tmp/hyp_ledger.jsonl --id <id> --category <cat> --verdict WIN|LOSE|NOISE --summary "<what>" --revisit-when "<condition>"
   python3 "$DIAG" proof-packet --workload <name> --claim "<claim>" --nsys ... --ncu ... --headroom ... --audit ... --faial ... --sanitize ... --diff ... --coverage ... --parity-passed --out /tmp/proof.json --strict
   python3 "$DIAG" codegen --catalog [--op <op>] [--json]   # browse all 22 ops, 9 rungs, accuracy x VRAM x BW matrix & KB trade-offs
   python3 "$DIAG" codegen --op imma|imma_s4|gemv|norm_quant|attn_decode|attn_prefill|attn_verify|gdn_ssm|moe_route|moe_gemm|lm_head_screen|trellis_dp|repack|rung_isa|train_bwd|train_opt|sublayer_l2|embed|sample|spec_ctrl|vision|collective --sm sm_89 [--rung r0_dp4a..r5_bw_rtx] [--rungs all|r0_dp4a,...] [--profile llm_dense|llm_speculative|llm_mla|llm_hybrid_gdn|llm_moe|train_full|vlm|autonomous_ring|repack|requant|llm_frontier|llm_diffusion] [--variants 1|regime|N] [--sm-count N] [--l2-mb F] [--vram-gb F] [--batch-size B] [--split-kv off|auto|S] [--split-size tok] [--batch-invariant] [--split-k off|auto|S] [--d-m-ptr] [--quant ...] [--epilogue ...] [--out-epilogue plain|fwht128_out|silu_i8out|resadd|sqrelu_i8out|gelu_i8out|i8_o8|argmax_partial] [--io-dtype fp32|i16_ue8m7|i8_ue8m7] [--kv-pack planar|paged_4k] [--scale-fmt ue8m7|ue5m3|f16|e8m0] [--fast-exp hw_ex2|cody_waite] [--anti-licm] [--mma-throughput auto|on|off] [-o out.cu] [--shared-header common.cuh] [--emit-bench bench.cu] [--emit-bundle dir --fusion-level L0|L1|L2 --model-traits ...] [--no-verify]
   python3 "$DIAG" codegen --profile llm_dense --rungs r2b_ada --variants regime --emit-bundle <bundle_dir> && python3 "$DIAG" bundle-build <bundle_dir> --rung r2b_ada && python3 "$DIAG" bundle-verify <bundle_dir> --check-fatbins --rung r2b_ada && python3 "$DIAG" bundle-autotune <bundle_dir> --rung r2b_ada --rounds 2
   python3 "$DIAG" codegen-perf-gate --mode all --full && python3 "$DIAG" codegen-lint --full
   ```
   - `codegen` *(experimental — still under active development; does not guarantee satisfactory results, optimality, or production readiness — always verify generated kernels/bundles end-to-end on target hardware)* resolves SM/rung limits from NVIDIA CUDA headers (`cuda_occupancy.h`, `cuda.h`, `cuda_fp8/fp4/bf16.hpp`, `cuda_pipeline_helpers.h`) and live `libcuda.so.1`, synthesizes wave-balanced multi-variant Policy candidates across all **22 ops & 9 rungs** (`r0_dp4a`, `r0b_volta`, `r1_turing`, `r2_ampere_dc`, `r2_ampere`, `r2b_ada`, `r3_hopper`, `r4_bw_dc`, `r5_bw_rtx`) and **12 turnkey profiles** (incl. `requant` for streaming GPU weight requantization, `llm_frontier` for Gated Attention / KDA / DSA / Zero-Expert MoE / mHC / Block AttnRes / Engram / MTP and `llm_diffusion` for Block-Diffusion unmasking + bidirectional attention; integer makespan `Split-KV` with `6/5` gate + `--batch-invariant`, deterministic 2-step `Split-K` with `0 ATOM/RED` + `--d-m-ptr`, L2-bounded `GROUP_M`, `Stream-K` `merge_divisor`, `+reserved_smem_bytes`, `sm_86/89` `88..120 @ 256t` dead-zone avoidance, `BK >= 64` on `sm_80+`, 0-BC XOR swizzles, return-by-value structs, Pure-INT `i16_ue8m7`/`i8_ue8m7`, full KV ladder, Cody-Waite 0-MUFU exp2, zero `#if __CUDA_ARCH__` except `#pragma nv_mma_throughput`-only guards), auto-probes CUDA 13.x+ `#pragma nv_mma_throughput` on MMA ops (`--mma-throughput auto`), and verifies via `hygiene` + `ptxas-matrix` + `audit --strict-int` + `sass-verify` + `faial --mode all --strict-cost` + `bundle-verify` + `bundle-autotune` + `codegen-perf-gate` (full spec: [references/codegen-specs.md](references/codegen-specs.md)).
   - `ptxas-matrix`, `audit`/`sass-verify` (`cuobjdump`), `faial`, and `cuda_ast` follow a strict **`host -> docker` fallback chain** (for `cuda_ast`: optional in-process Python `tree-sitter` + `tree-sitter-cuda` via `uv pip install tree-sitter tree-sitter-cuda` or `uv run --with tree-sitter --with tree-sitter-cuda`, then existing host `tree-sitter` CLI, then Docker — zero host `PATH` mutation): host `nvcc` + `cuobjdump` are used per-arch whenever the host toolkit supports the target SM (including `sm_61`/`sm_70` on CUDA 12.4 hosts), and unsupported rungs or missing host binaries transparently fall back to the bundled minimal warm Docker images (`gpu-triage-cuda-legacy:12.4` for `sm_61`/`sm_70`, `gpu-triage-cuda-modern:13.4` for `sm_75..sm_121a` or `--docker-modern`, `gpu-triage-faial:2024.08` when native host `faial-drf`/`faial-cost`/`cu-to-json` are absent). `ptxas-matrix` asserts `0 B STACK`, `0 spills`, `0 STL/LDL`, `0 warnings`, and filters `ptxas 13+` `CALL.REL.NOINC` exit/warp-collective micro-thunks (printing callee details on any real `OUTLINED_CALL`). Run `hygiene`/`audit`/`ptxas-matrix`/`sanitize` across **all** active targets, never a cherry-picked subset.
   - `diff` fails closed on `0` matched kernels (`DIFF_ZERO_KERNEL_OVERLAP`) and catches template-parameter renames via unique base-name fallback.
   - Stop after 3 consecutive noise-level candidates and re-profile from Step 0.

---

## Full Reference Docs (Read On Demand)
- **[references/codegen-specs.md](references/codegen-specs.md)** — Full `gpu_diag.py codegen` specification *(experimental / under active development; does not guarantee satisfactory results)*: all 22 ops & modes (incl. frontier LLM & diffusion patterns), 9 hardware rungs (`r0_dp4a..r5_bw_rtx`), 12 turnkey profiles, multi-variant `bundle-build`/`bundle-verify`/`bundle-autotune`, `codegen-perf-gate`, and closed-loop gates.
- **[references/gpu-autonomy-and-levers.md](references/gpu-autonomy-and-levers.md)** — GPU autonomy patterns, Pure-INT/Ozaki-2/3/bit-trick catalog, SASS `IMAD` cycle table, Dense/MoE/Hybrid lever matrix.
- **[references/diagnosis-matrix.md](references/diagnosis-matrix.md)** — Full `nsys`/`ncu` signal-to-fix lookup, bare-metal rules, measurement traps.
- **[references/recipes-index.md](references/recipes-index.md)** & **[references/kb-domains/README.md](references/kb-domains/README.md)** — `WIN`/`CONDITIONAL`/`ANTI` recipes split by domain (query via `gpu_diag.py recipes --list-domains` / `--domain <domain>` / `advise` / `triage --read-recipes`; regenerate via `kb-reindex`).

---

## Intel Arc / Xe Backend (Full CUDA Parity Workflow)

`gpu_diag.py` includes full Intel Arc / Xe parity (Alchemist `acm-g10`/`g11`, Battlemage `bmg-g21`/`g31`, Lunar Lake `lnl-m`, Panther Lake `ptl-h`) emitting **native Intel Xe `kind="xe_trace"`, `kind="xe_hotspots"`, and `kind="xe_audit"` JSON** so the entire downstream pipeline (`triage`, `manifest`, `headroom`, `advise`, `scaffold-response`, `check-coverage`, `diff`, `cost-fit`, `ablate`, `proof-packet`, `ledger`) works identically to CUDA.

### Required Dependencies (Ubuntu 24.04 Noble + Intel Arc)

1. **Repositories:**
   - Intel Graphics PPA: `sudo add-apt-repository -y ppa:kobuk-team/intel-graphics`
   - Intel oneAPI APT repo: `https://apt.repos.intel.com/oneapi all main`
2. **Driver & Compute Runtime:**
   - `libze1`, `libze-dev`, `libze-intel-gpu1`, `intel-opencl-icd`, `libigc2` (ships `libiga64.so`), `intel-ocloc`, `mesa-vulkan-drivers`, `vulkan-tools`, `intel-media-va-driver-non-free`
3. **Compilers & Libraries (for SYCL / `xe-ocloc-matrix`):**
   - `intel-oneapi-compiler-dpcpp-cpp` (`icx`/`icpx`), `intel-oneapi-mkl-devel`, `cmake`, `ninja-build`
4. **Profilers, Telemetry & Validation Layers:**
   - `intel-gpu-tools` (`intel_gpu_top` — Render/Compute/Blitter/DMA/Freq/Power JSON telemetry for BOTH Vulkan & SYCL)
   - `xpu-smi` (GPU VRAM, temperature, power, telemetry)
   - `intel-oneapi-vtune` (`vtune -collect gpu-offload` and `vtune -collect gpu-hotspots` — EU Active/Stalled/Idle, XMX/DPAS, SLM, L3/GDDR6 BW)
   - `intel-pti-1.1`, `intel-pti-dev-1.1` + **`unitrace`** (built from `https://github.com/intel/pti-gpu` -> `~/.local/bin/unitrace` — lightweight per-kernel Level Zero/SYCL Chrome traces & `--metric-query`)
   - `vulkan-validationlayers` (Vulkan `VK_LAYER_KHRONOS_validation` for `xe-sanitize`)
   - Optional Roofline: `intel-oneapi-advisor`
5. **Kernel Sysctl Permissions (mandatory for OA/EU hardware counters & PMU without root):**
   ```bash
   sudo sysctl -w dev.i915.perf_stream_paranoid=0 kernel.perf_event_paranoid=-1
   printf "dev.i915.perf_stream_paranoid = 0\nkernel.perf_event_paranoid = -1\n" | sudo tee /etc/sysctl.d/99-intel-gpu-perf.conf
   ```
   *(Sysfs clock locking uses passwordless `sudo -n` on `/sys/class/drm/card0/gt_{min,max,boost}_freq_mhz` + `gt/gt0/slpc_ignore_eff_freq=1` to prevent GuC SLPC `600 MHz` short-burst stalls, or `device/tile0/gt0/freq0/*` on `xe` KMD.)*

### Mandatory 4-Step Intel Xe Loop (1-to-1 CUDA Parity)

```bash
DIAG="<skill_dir>/scripts/gpu_diag.py"

# Step 0 — Quiet Box, ReBAR (BAR2=8G), Sysfs Clocks, PMU & Toolchain Check
python3 "$DIAG" env-check      # auto-routes to xe-env-check on Intel Arc hosts

# Step 1a — Clock-Locked Timeline Capture (emits native `kind=xe_trace` JSON)
#   --profiler auto|unitrace|vtune|pmu (pmu works for ALL engines incl. Vulkan/Rust; unitrace/vtune give per-kernel SYCL/L0 timelines)
python3 "$DIAG" xe-trace --profiler auto --clocks 2400 --best-of 1 --json-out /tmp/xe_nsys.json -- <cmd>

# Step 1b — Hardware Hotspots Capture (VTune gpu-hotspots -> native `kind=xe_hotspots` JSON: EU Active/Stalled/Idle, XMX/DPAS, SLM, GDDR6 BW)
python3 "$DIAG" xe-hotspots --mode overview --clocks 2400 --json-out /tmp/xe_ncu.json -- <cmd>

# Step 1c — Xe ISA Inspection, Declarative Signature Proof & Binary/Source Audit (IGC `.asm`, AOT ZEBin ELF `.so`/exe, `.ze_info` v1.74 `spill_size`/`private_size`, & Mesa ANV `INTEL_DEBUG=cs`)
python3 "$DIAG" xe-isa-inspect --backend auto --grep "dpas|scratch|send" -- <cmd>
python3 "$DIAG" xe-isa-verify  --expect zero_spill no_private_mem no_fp64 simd8_xmx no_byte_slm no_d16_slm no_int32_mul_emul --dump-dir /tmp/xe_isa_dump
python3 "$DIAG" xe-audit       --dump-dir <aot_exe_or_so_or_dump_dir> --src-dir <src> --json-out /tmp/xe_audit.json

# Step 1d — Formal Static Proofs (Faial OpenCL + Clang/LLVM Sync + SPIR-V), Cross-Rung GPU/CPU Matrices, Per-Instruction GTPin & Multi-Backend Sanitizers
python3 "$DIAG" xe-faial        <kernel.cl> --arch auto|acm-g10|bmg-g21|avx512 --mode all -b 128        # DRF + barrier-div + 16-bank Xe SLM BC + global UA (`faial <file.cl>` auto-routes here)
python3 "$DIAG" xe-sync-check   <kernel.cl|kernel.spv> [--strict-subgroup]                              # Clang `-x cl -target spir64` LLVM UniformityAnalysis + split-barrier pairing + `spirv-val`
python3 "$DIAG" xe-ocloc-matrix <kernel.cl|kernel.spv|kernel.cpp> --archs all|dgpu|igpu|full [--max-grf 128] [--wg-threads 256] [--full]
python3 "$DIAG" xe-cpu-matrix   <kernel.cl|kernel.spv|kernel.cpp> --archs default|all|client|server|intel_client|amd_client|amd|amd_avx2|amd_avx512|all_x86 [--compiler auto|clang++|g++] [--max-stack-bytes 256] [--forbid-scalar-fallback]  # Intel + AMD Zen 1..5 (`opencl-aot` for `.cl`/`.spv`, `clang++`/`g++` for `.c`/`.cpp` + `objdump` + `llvm-mca`)
python3 "$DIAG" xe-cpu-audit    <kernel.cl|kernel.cpp|kernel.s> --arch avx2|avx512|spr|znver1|znver3|znver4|znver5 [--compiler auto|clang++|g++] --json-out /tmp/cpu_audit.json  # catches spills, scalar fallback, gathers, double-pumped Zen4 ZMM, Zen1/2 BMI2 pdep/pext, scalar libm calls, & missed VNNI
python3 "$DIAG" xe-cpu-isa-verify <kernel.cl|kernel.cpp|kernel.s> --expect no_stack_spill simd_avx2_or_wider no_scalar_fallback no_vpgather no_zmm_cross_lane_storm no_bmi2_pdep_pext no_scalar_libm_call
python3 "$DIAG" xe-predict      --live-bytes-per-lane 400 --simd 16 --slm 8192 --wg-threads 256 --archs all [--needs-xmx] [--needs-block2d] [--caps-only]
python3 "$DIAG" xe-sanitize     --backend auto|oclgrind|icpx-asan|icpx-msan|icpx-tsan|cliloader|l0|vulkan -- <cmd>
python3 "$DIAG" xe-gtpin        --tool simdprof|latency|slm_bc [--clocks 2400] -- <cmd>                 # Per-BBL active SIMD efficiency & SLM bank conflicts
python3 "$DIAG" xe-trace        --profiler cliloader --json-out /tmp/ocl_trace.json -- <cmd>            # Works on BOTH Intel Xe GPU OpenCL and Intel CPU OpenCL
python3 "$DIAG" hygiene         <src_dir_or_kernel.cl> --strict                                         # Extension-routed (`config/file_routing.toml`) OpenCL/SYCL/Xe rules + `jscpd`
# All external native tools use strict `host -> docker` fallback via `config/docker_images.toml` (`gpu_diag.py docker ensure xe-opencl xe-cpu-aot oclgrind opencl-intercept xe-gtpin`).

# Step 1e — Full Unified Triage, Coverage Gate, Diff & Causal Ablation (exact same pipeline as CUDA!)
python3 "$DIAG" triage --xe-trace /tmp/xe_trace.json --xe-hotspots /tmp/xe_hotspots.json --xe-audit /tmp/xe_audit.json --out-dir /tmp/xe_triage
python3 "$DIAG" check-coverage /tmp/xe_triage/diag_manifest.json /tmp/xe_triage/diag_response.json --headroom /tmp/xe_triage/diag_headroom.json
python3 "$DIAG" ablate --champion "<cmd1>" --variant baseline="<cmd2>" --clocks 2400 --iters 3
```
