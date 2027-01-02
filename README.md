<div align="center">

<img src="assets/banner.jpg" alt="gpu-profile-triage — CUDA, Intel Xe, x86 SIMD &amp; Faial Agent Skill" width="100%">

# gpu-profile-triage

**Evidence-gated profiling, ISA auditing, and formal verification across NVIDIA CUDA, Intel Arc/Xe, and Intel/AMD x86_64 SIMD for AI coding agents.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20(stdlib%20only)-3776AB?style=flat-square&logo=python&logoColor=white)](#dependencies)
[![NVIDIA CUDA](https://img.shields.io/badge/CUDA-sm__61..sm__121a%20%C2%B7%20IMMA%2FSASS-76B900?style=flat-square&logo=nvidia&logoColor=white)](#target-scope--limitations)
[![Intel Xe](https://img.shields.io/badge/Intel%20Xe-Alchemist..Panther%20Lake%20%C2%B7%20XMX-0071C5?style=flat-square&logo=intel&logoColor=white)](#target-scope--limitations)
[![x86 SIMD](https://img.shields.io/badge/x86__64%20SIMD-Zen%201..5%20%26%20AVX--512-ED1C24?style=flat-square)](#target-scope--limitations)
[![KB: Recipes Index](https://img.shields.io/badge/KB-11%20Domains%20%C2%B7%20Recipes%20Index-1f2937?style=flat-square)](references/recipes-index.md)

[Install](#install-for-ai-agents) · [Antigravity Hooks (Wiki)](https://github.com/ChezRD/gpu-profile-triage/wiki/Antigravity-Integration) · [Workflow](#how-it-works) · [Dependencies](#dependencies) · [Limitations](#target-scope--limitations)

</div>

---

AI agents guess when optimizing GPU and SIMD kernels. They misread partial profiler tables, ignore register spills, bank conflicts, double-pumped execution pipes, or microcode traps, and accept slow workarounds.

`gpu-profile-triage` bundles a standalone skill (`SKILL.md`), a zero-dependency Python CLI (`scripts/gpu_diag.py`), declarative TOML configs (`config/`), self-building `host -> docker` fallback containers (`docker/`), and a multi-domain silicon-verified recipe knowledge base (`references/recipes/` + `references/recipes-metal/`) into one fail-closed loop.

## What You Get

- **Clock-locked capture & unified triage (CUDA + Intel Xe)** — `nsys-capture` / `ncu-capture` (NVIDIA) and `xe-trace` / `xe-hotspots` / `xe-gtpin` (Intel `unitrace`, VTune, PMU, `cliloader`, GTPin) lock GPU clocks and feed one unified `triage` -> `F001..F0NN` manifest; `check-coverage` blocks edits until every finding has a numeric disposition.
- **NVIDIA CUDA SASS, formal & Pure-INT gates** — `audit`, `sass-verify`, `sass-conflicts`, `sync-check` (LLVM UniformityAnalysis), `faial` (Z3 DRF/BC/UA), `ptxas-matrix` (`sm_61..sm_121a`), `hygiene --strict` (+ `jscpd`), and 4-tool `sanitize` (`memcheck`, `initcheck`, `racecheck`, `synccheck`).
- **Intel Arc / Xe parity (OpenCL · SPIR-V · SYCL · Vulkan)** — `xe-audit`, `xe-isa-verify` (IGC `.asm`, ZEBin `.ze_info`, Mesa ANV), `xe-ocloc-matrix` (`acm-g10..ptl-h`), `xe-predict`, `xe-faial` (16-bank Xe SLM BC + OpenCL DRF/UA), `xe-sync-check` (Clang SPIR-V uniformity + split-barrier pairing + `spirv-val`), `xe-sanitize` (Oclgrind, `icpx` DeviceSanitizer ASan/MSan/TSan, `cliloader`, L0/Vulkan layers), and OpenCL/SYCL `hygiene`.
- **Intel & AMD x86_64 CPU SIMD auditing (`.cl`/`.spv` & native `.c`/`.cpp`)** — `xe-cpu-matrix`, `xe-cpu-audit`, and `xe-cpu-isa-verify` compile via `opencl-aot` or `clang++`/`g++`, disassemble with `objdump -d -r`, and model throughput via `llvm-mca` across Intel (`sse4.2..gnr`) and AMD Zen (`znver1..znver5_mobile`) — catching double-pumped 2×256-bit Zen 4 AVX-512 cross-lane stalls, Zen 1/2 BMI2 `pdep`/`pext` microcode traps, scalar `libm` PLT cliffs, GCC SROA spills, and missed VNNI auto-vectorization.
- **100% TOML SSoT & experimental `codegen`** — all arch tables, paths, regexes, thresholds, file-extension routes, and Docker images live in `config/*.toml`. `codegen` *(experimental, under active development)* synthesizes target-SM CUDA kernels from templates.

## How It Works

<p align="center">
  <img src="assets/workflow.svg" alt="Evidence-gated 5-stage workflow (Baseline, Capture, Triage + KB, 100% Coverage Gate, Edit &amp; Prove) across CUDA, Intel Xe, and x86 SIMD with Host-to-Docker fallback chain and optional Antigravity lifecycle guard" width="100%">
</p>

Example compact output across backends:

```text
NCU Report: kernel.ncu-repz (1 kernels, full)
  [0] k_imma_gemm<128, 64> | 90.7us SM=54.5% DRAM=94.6% TC=56.6% L2=87.5% occ=24.7/33.3% regs=111 MIO=1.3%(0.29x) BC=0
PTXAS Cross-Rung Matrix: kernel.cu | PASS | 6 row(s) across 6 arch(s) (0 B stack, 0 spills)
Intel Xe OCLOC Matrix: PASS | target=gemm.cl | rungs=6/6 | max_grf=128 | worst_occ=50.0%
CPU SIMD/OpenCL ISA Audit (znver4): PASS (WARNINGS) | kernels=1 | spills=0 | dp_avx512=1 | bmi2_mcode=0 | libm=0 | vnni_miss=0
```

---

## Target Scope & Limitations

> [!IMPORTANT]
> Calibrated on real silicon across **NVIDIA `sm_89` Ada Lovelace** (`IMMA`/`BMMA`/`dp4a` Pure-INT, Ozaki-2, quantized KV), **Intel Arc `acm-g10` Alchemist** (+ Xe2/Xe3 AOT rungs), and **AMD Zen+ (`znver1`) & Zen 4 (`znver4`)** x86_64 CPUs, with an additional **Apple Metal / ANE** recipe domain in `references/recipes-metal/`.

Real boundaries to know before adopting:

- **Linux host primary** — live GPU/CPU host checks read `/proc` & `/sys` and invoke Linux NVIDIA/Intel/LLVM CLI tools.
- **Consumer calibration** — CUDA default cycle weights (`FFMA=1c`, `INT32=2c`, `IMAD.WIDE=4c`, `F2I/MUFU=8c`) and Pure-INT rules target consumer `sm_86`/`sm_89`/`sm_120`; Intel Xe live hooks target Arc Alchemist/Battlemage (`i915`/`xe` KMD); AMD Zen rules explicitly separate double-pumped 2×128b `znver1` and 2×256b `znver4`/`znver5_mobile` from full-width 512b `znver5`.
- **Live profiling needs privileges** — NVIDIA `ncu-capture` / `--clocks` need `NVreg_RestrictProfilingToAdminUsers=0` (with `--no-sudo`) or passwordless `sudo -n` for `ncu`/`nvidia-smi`; Intel OA/EU counters and sysfs clock locks need `dev.i915.perf_stream_paranoid=0`, `kernel.perf_event_paranoid=-1`, and passwordless `sudo -n` on DRM GT freq sysfs. Offline trace parsing, `faial`, `sync-check`, and ISA audits need no privileges.
- **Docker fallback for missing host tools** — every external verifier follows a `host -> docker` fallback chain (`config/docker_images.toml` + `docker/Dockerfile.*`), auto-building minimal warm TTL containers on demand when host binaries or legacy/cross-arch toolchains are absent.
- **Upstream `faial-cost` limits** — loops with thread-local runtime bounds or some C++20 lambda captures cannot be unrolled symbolically; back up clean `faial --mode drf` with `sass-conflicts` and `sanitize`.
- **`codegen` is under active development (experimental)** — `gpu_diag.py codegen` (kernel synthesis, multi-rung bundles, requant pipelines, and autotuning) is still WIP and does **not** guarantee satisfactory results, optimality, or production readiness across all ops, codecs, or GPUs. Its tests are excluded from default runs (`scripts/run_tests.py`) and enabled explicitly via `--codegen`.

---

## Install for AI Agents

Give an agent this block to add the skill as a git submodule and verify the host toolchain:

```bash
# 1. Add as a submodule in your repo
git submodule add -b main https://github.com/ChezRD/gpu-profile-triage.git .agents/skills/gpu-profile-triage
git submodule update --init --recursive .agents/skills/gpu-profile-triage

# 2. Verify KB integrity and local GPU/CPU toolchain
DIAG=".agents/skills/gpu-profile-triage/scripts/gpu_diag.py"
python3 "$DIAG" kb-lint --full
python3 "$DIAG" env-check

# 3. Optional: pre-build Docker fallback images (only those you need)
python3 "$DIAG" docker ensure faial cuda-legacy          # NVIDIA formal + sm_61/sm_70
python3 "$DIAG" docker ensure xe-opencl xe-cpu-aot       # Intel Xe / OpenCL / x86 CPU AOT

# 4. Run core self-tests (auto-detects host capabilities; pass `--codegen` to include experimental codegen tests)
python3 .agents/skills/gpu-profile-triage/scripts/run_tests.py --fast
```

> [!TIP]
> **Using Google Antigravity?** See the **[Antigravity Integration & Anti-Inaction Hooks Wiki](https://github.com/ChezRD/gpu-profile-triage/wiki/Antigravity-Integration)** to wire [`scripts/agy_triage_guard.py`](scripts/agy_triage_guard.py) into `hooks.json` so the agent cannot skip `check-coverage`, loop blindly on kernel edits, or ignore `faial`/`audit` warnings (includes a 1-click copy-paste setup prompt for your agent).

<details>
<summary><b>Standalone install, live profiling permissions &amp; Docker cleanup</b></summary>

**Standalone install (no git submodule):**

```bash
SKILL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/agent-skills/gpu-profile-triage"
git clone --depth 1 https://github.com/ChezRD/gpu-profile-triage.git "$SKILL_DIR"
python3 "$SKILL_DIR/scripts/gpu_diag.py" kb-lint --full
```

**Enabling live profiling without interactive passwords:**
- **NVIDIA:** add `options nvidia NVreg_RestrictProfilingToAdminUsers=0` to `/etc/modprobe.d/nvidia-profiling.conf` (and pass `--no-sudo` to `ncu-capture`), or allow passwordless `sudo -n` strictly for `ncu` and `nvidia-smi`.
- **Intel Arc / Xe:** set `dev.i915.perf_stream_paranoid = 0` and `kernel.perf_event_paranoid = -1` in `/etc/sysctl.d/99-intel-gpu-perf.conf`.

**Stopping idle pooled containers:**

```bash
python3 "$DIAG" docker down    # stop warm containers
python3 "$DIAG" docker prune   # remove managed images too
```

</details>

---

## Dependencies

`scripts/gpu_diag.py` uses **Python stdlib only** — zero `pip` packages. Every platform toolchain is optional and auto-detected (`host -> docker` fallback where bundled):

| Tool | Needed for | Notes |
| --- | --- | --- |
| **Python >= 3.10** | Everything | Core CLI, TOML SSoT configs, BM25 KB search, tiered `run_tests.py` |
| **NVIDIA CUDA Toolkit** (`nvcc`, `cuobjdump`, `nvdisasm`, `compute-sanitizer`, `nsys`, `ncu`) | CUDA profiling, SASS & sanitizer gates | `nsys*`, `ncu*`, `audit`, `sass-verify`, `ptxas-matrix`, `sanitize` |
| **Intel Xe / oneAPI** (`ocloc`, `unitrace`, `vtune`, `opencl-aot`, `gtpin`, `oclgrind`, `cliloader`) | Intel Arc/Xe & OpenCL CPU | `xe-trace`, `xe-hotspots`, `xe-audit`, `xe-ocloc-matrix`, `xe-gtpin`, `xe-sanitize` |
| **LLVM / C++** (`clang++`/`g++`, `opt`, `spirv-val`, `objdump`, `llvm-mca`) | Sync proofs & x86_64 CPU SIMD | `sync-check`, `xe-sync-check`, `xe-cpu-matrix`, `xe-cpu-audit`, `xe-cpu-isa-verify` |
| **Docker** | Formal & fallback containers | Auto-builds `faial`, `cuda-legacy`, `cuda-modern`, `xe-opencl`, `xe-cpu-aot`, `oclgrind`, `opencl-intercept`, `xe-gtpin` |
| `c++filt`, `jscpd`, `ruff` | Optional | Demangling, `hygiene` clone check, Python static lint |

---

## CLI & Layout

<details>
<summary><b>Subcommands &amp; Repository Layout</b></summary>

| Stage | Subcommands |
| --- | --- |
| **Environment & Capture** | `env-check`, `nsys-capture`, `ncu-capture`, `xe-trace`, `xe-hotspots`, `xe-gtpin`, `docker`, `cost-fit` |
| **Analysis & Triage** | `nsys`, `ncu`, `sass-stalls`, `sass-conflicts`, `sass-inspect`, `xe-isa-inspect`, `xe-predict`, `triage`, `manifest`, `headroom`, `advise`, `scaffold-response`, `check-coverage`, `show` |
| **Static, Formal & Cross-Arch** | `audit`, `xe-audit`, `xe-cpu-audit`, `hygiene`, `sync-check`, `xe-sync-check`, `sass-verify`, `xe-isa-verify`, `xe-cpu-isa-verify`, `faial`, `xe-faial`, `ptxas-matrix`, `xe-ocloc-matrix`, `xe-cpu-matrix`, `sanitize`, `xe-sanitize`, `codegen` *(experimental)* |
| **KB & Proof** | `recipes`, `kb-lint`, `kb-reindex`, `route-sim`, `diff`, `ablate`, `ledger`, `proof-packet` |

```text
gpu-profile-triage/
├── SKILL.md            # Agent workflow contract (CUDA · Intel Xe · x86_64 SIMD)
├── README.md           # Project overview & setup
├── LICENSE             # MIT License
├── config/             # Declarative TOML SSoT (rungs, ISA gates, routing, Docker, KB domains)
├── assets/             # Header banner & workflow diagram
├── docker/             # Self-contained CUDA, Faial, Intel Xe/OpenCL, CPU AOT, Oclgrind & GTPin Dockerfiles + shims
├── templates/          # Canonical Policy-parameterized kernel primitives & skeletons
├── references/         # Domain-sharded recipe KB (11 domains), index, diagnosis matrix & lever tables
└── scripts/            # gpu_diag.py, agy_triage_guard.py, run_tests.py, gpu_diag_lib/, tests/
```

</details>

---

## License

[MIT](LICENSE)
