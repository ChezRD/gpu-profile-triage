<div align="center">

<img src="assets/banner.jpg" alt="gpu-profile-triage — CUDA IMMA/INT SASS &amp; Faial Agent Skill" width="100%">

# gpu-profile-triage

**Evidence-gated CUDA profiling, SASS auditing, and formal verification for AI coding agents.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20(stdlib%20only)-3776AB?style=flat-square&logo=python&logoColor=white)](#dependencies)
[![Target: sm_89 Ada](https://img.shields.io/badge/Target-sm__89%20Ada%20%C2%B7%20IMMA%2FINT-76B900?style=flat-square&logo=nvidia&logoColor=white)](#target-scope--limitations)
[![KB: Recipes Index](https://img.shields.io/badge/KB-Recipes%20Index-1f2937?style=flat-square)](references/recipes-index.md)

[Install](#install-for-ai-agents) · [Antigravity Hooks (Wiki)](https://github.com/ChezRD/gpu-profile-triage/wiki/Antigravity-Integration) · [Workflow](#how-it-works) · [Dependencies](#dependencies) · [Limitations](#target-scope--limitations)

</div>

---

AI agents guess when optimizing CUDA kernels. They misread partial profiler tables, ignore spills or bank conflicts, and accept slow workarounds.

`gpu-profile-triage` bundles a standalone skill (`SKILL.md`), a zero-dependency Python CLI (`scripts/gpu_diag.py`), self-building Docker containers (`docker/`), and a curated recipe knowledge base (`references/recipes/`) into one fail-closed loop.

## What You Get

- **Clock-locked capture & parsing** — `nsys-capture` and `ncu-capture` lock GPU clocks, translate C++ template names, and derive exact warp-stall `%` on Nsight Compute 2025/2026.
- **100% coverage gate** — `triage` groups every bottleneck into `F001..F0NN`; `check-coverage` blocks edits until every finding has a numeric disposition.
- **SASS & Pure-INT auditing** — `audit` and `sass-verify` enforce 0 B stack spills, catch unintended FP32/FP16 global or SMEM materialization, and separate 64-bit pointer `IMAD.WIDE` from scalar math via CFG liveness.
- **Formal, cross-arch proof & experimental codegen** — `faial` proves data-race and bank-conflict freedom in a pooled Docker container; `ptxas-matrix` compiles across `sm_61..sm_121a`; `sanitize` runs all 4 `compute-sanitizer` tools; `codegen` *(experimental, under active development)* synthesizes target-SM kernels from templates.

## How It Works

<p align="center">
  <img src="assets/workflow.svg" alt="Evidence-gated 5-stage workflow (Baseline, Capture, Triage + KB, 100% Coverage Gate, Edit &amp; Prove) with Host-to-Docker fallback chain and optional Antigravity lifecycle guard" width="100%">
</p>

Example compact output on a live kernel:

```text
NCU Report: kernel.ncu-repz (1 kernels, full)
  [0] k_imma_gemm<128, 64> | 90.7us SM=54.5% DRAM=94.6% TC=56.6% L2=87.5% occ=24.7/33.3% regs=111 MIO=1.3%(0.29x) BC=0
      Stalls: long_scoreboard=43.4% math_pipe_throttle=21.3% wait=12.1% barrier=6.9% | mio_pcsamp=2.46%
PTXAS Cross-Rung Matrix: kernel.cu | PASS | 6 row(s) across 6 arch(s) (0 B stack, 0 spills)
```

---

## Target Scope & Limitations

> [!IMPORTANT]
> Built for **`IMMA` / `BMMA` / `dp4a` Pure-INT pipelines** (sub-8-bit / sub-5-bit weights, Ozaki-2, quantized KV caches) and calibrated on **consumer NVIDIA `sm_89` Ada Lovelace (RTX 4060 Ti 16 GB)**.

Real boundaries to know before adopting:

- **Linux only** — host checks read `/proc` & `/sys` and call Linux NVIDIA CLI tools.
- **Consumer Ada bias** — default cycle weights (`FFMA=1c`, `INT32=2c`, `IMAD.WIDE=4c`, `F2I/MUFU=8c`) and Pure-INT rules target consumer `sm_86`/`sm_89`/`sm_120`. Datacenter GPUs (`sm_80`/`sm_90a`/`sm_100a`) have different FP64/TMA/WGMMA ratios, though `ptxas-matrix` still checks spills across `sm_61..sm_121a`.
- **Live profiling needs privileges** — `ncu-capture` and `--clocks` need either `NVreg_RestrictProfilingToAdminUsers=0` (with `--no-sudo`) or passwordless `sudo -n` for `ncu` and `nvidia-smi`. Offline trace parsing and static audits need no privileges.
- **Docker for formal & legacy checks** — `faial` (DRF/BC/UA) and legacy `sm_61`/`sm_70` `ptxas-matrix` auto-build bundled Docker images on first run and reuse a warm TTL container.
- **Upstream `faial-cost` limits** — loops with thread-local runtime bounds or some C++20 lambda captures cannot be unrolled symbolically; back up clean `faial --mode drf` with `sass-conflicts` and `sanitize`.
- **`codegen` is under active development (experimental)** — `gpu_diag.py codegen` (kernel synthesis, multi-rung bundles, requant pipelines, and autotuning) is still WIP and does **not** guarantee satisfactory results, optimality, or production readiness across all ops, codecs, or GPUs. Treat generated output as experimental and verify correctness and performance end-to-end on target hardware.

---

## Install for AI Agents

Give an agent this block to add the skill as a git submodule and verify the host toolchain:

```bash
# 1. Add as a submodule in your repo
git submodule add -b main https://github.com/ChezRD/gpu-profile-triage.git .agents/skills/gpu-profile-triage
git submodule update --init --recursive .agents/skills/gpu-profile-triage

# 2. Verify KB integrity and local GPU/profiler environment
DIAG=".agents/skills/gpu-profile-triage/scripts/gpu_diag.py"
python3 "$DIAG" kb-lint --full
python3 "$DIAG" env-check

# 3. Optional: pre-build Faial + CUDA 12.4 Docker images (if Docker is installed)
python3 "$DIAG" docker ensure faial cuda-legacy

# 4. Run self-tests (auto-detects local GPU arch; skips missing optional tools)
python3 .agents/skills/gpu-profile-triage/scripts/test_gpu_diag.py
```

> [!TIP]
> **Using Google Antigravity?** See the **[Antigravity Integration & Anti-Inaction Hooks Wiki](https://github.com/ChezRD/gpu-profile-triage/wiki/Antigravity-Integration)** to wire [`scripts/agy_triage_guard.py`](scripts/agy_triage_guard.py) into `hooks.json` so the agent cannot skip `check-coverage`, loop blindly on `.cu` edits, or ignore `faial`/`audit` warnings (includes a 1-click copy-paste setup prompt for your agent).

<details>
<summary><b>Standalone install, live profiling permissions &amp; Docker cleanup</b></summary>

**Standalone install (no git submodule):**

```bash
SKILL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/agent-skills/gpu-profile-triage"
git clone --depth 1 https://github.com/ChezRD/gpu-profile-triage.git "$SKILL_DIR"
python3 "$SKILL_DIR/scripts/gpu_diag.py" kb-lint --full
```

**Enabling `ncu` / clock-locking without interactive passwords:**
- Kernel module option: add `options nvidia NVreg_RestrictProfilingToAdminUsers=0` to `/etc/modprobe.d/nvidia-profiling.conf`, reboot, and pass `--no-sudo` to `ncu-capture`.
- Or allow passwordless `sudo -n` strictly for `ncu` and `nvidia-smi` in `/etc/sudoers.d/gpu-triage`.

**Stopping idle pooled containers:**

```bash
python3 "$DIAG" docker down    # stop warm containers
python3 "$DIAG" docker prune   # remove managed images too
```

</details>

---

## Dependencies

`scripts/gpu_diag.py` uses **Python stdlib only** — zero `pip` packages.

| Tool | Needed for | Notes |
| --- | --- | --- |
| **Python >= 3.10** | Everything | Core CLI, KB search, unit tests |
| **CUDA Toolkit** (`nvcc`, `cuobjdump`, `nvdisasm`, `compute-sanitizer`) | Compile, SASS & sanitizer gates | `audit --binary`, `sass-verify`, `ptxas-matrix`, `sanitize` |
| **NVIDIA Driver + `nvidia-smi`** | Live GPU runs | `env-check`, GPU arch detection, `--clocks` |
| **Nsight Systems (`nsys`) & Nsight Compute (`ncu`)** | Profiling | `nsys*`, `ncu*`, `sass-stalls`, `sass-conflicts`, `triage` |
| **Docker** | Formal & legacy checks | Auto-builds `faial:2024.08`, `cuda-legacy:12.4`, optional `cuda-modern:13.4` |
| `c++filt`, `jscpd`, `ruff` | Optional | Demangling, `hygiene` clone check, Python lint test |

---

## CLI & Layout

<details>
<summary><b>Subcommands &amp; Repository Layout</b></summary>

| Stage | Subcommands |
| --- | --- |
| **Environment & Capture** | `env-check`, `nsys-capture`, `ncu-capture`, `docker`, `cost-fit` |
| **Analysis & Triage** | `nsys`, `ncu`, `sass-stalls`, `sass-conflicts`, `sass-inspect`, `triage`, `manifest`, `headroom`, `advise`, `scaffold-response`, `check-coverage`, `show` |
| **Static, Formal & Codegen** | `audit`, `hygiene`, `sync-check`, `sass-verify`, `faial`, `ptxas-matrix`, `sanitize`, `codegen` |
| **KB & Proof** | `recipes`, `kb-lint`, `route-sim`, `diff`, `ablate`, `ledger`, `proof-packet` |

```text
gpu-profile-triage/
├── SKILL.md            # Agent workflow contract
├── README.md           # Project overview & setup
├── LICENSE             # MIT License
├── assets/             # Header banner & workflow diagram (SVG)
├── docker/             # Patched Faial (OCaml) + CUDA 12.4 / 13.4 Dockerfiles & shims
├── templates/cuda/     # Canonical Policy-parameterized CUDA primitives & skeletons
├── references/         # Curated recipes, index, diagnosis matrix & lever tables
└── scripts/            # gpu_diag.py, agy_triage_guard.py, gpu_diag_lib/, tests/
```

</details>

---

## License

[MIT](LICENSE)
