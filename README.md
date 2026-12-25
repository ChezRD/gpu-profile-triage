<p align="center">
  <img src="assets/banner.jpg" alt="gpu-profile-triage — CUDA IMMA/INT SASS &amp; Faial Agent Skill" width="100%">
</p>

# gpu-profile-triage

Standalone AI coding-agent skill, unified CUDA profiling/verification CLI (`scripts/gpu_diag.py`), self-contained Docker toolchain (`docker/`), and 348-recipe empirical knowledge base (`references/recipes/`) for zero-guessing GPU kernel optimization.

## Purpose & Target Pipeline

`gpu-profile-triage` enforces a fail-closed profiling and verification workflow so agents and engineers stop guessing from partial profiler tables, cherry-picked benchmarks, or unverified SASS assumptions:

- **Primary target:** `IMMA` (`s8.s8` / `u8.s8` / `s4.s4`), `BMMA` (1-bit), and `dp4a` **Pure-INT quantized pipelines** (sub-8-bit / sub-5-bit weight unpack, Ozaki-2 / CRT integer-tensor FP32 emulation, quantized KV caches, fused epilogues, and GPU-autonomous CUDA Graph loops).
- **Hardware calibration:** SASS pipe-cycle weights (`FFMA/FADD = 1.0c`, `INT32/IMAD/I2FP = 2.0c`, `IMAD.WIDE/HI = 4.0c`, `F2I/I2F/MUFU = 8.0c` on `VQ_MUFU`), occupancy heuristics, and empirical KB cards are calibrated primarily on **consumer NVIDIA `sm_89` Ada Lovelace (RTX 4060 Ti 16 GB, 34 SMs, 288 GB/s, 165 W)**.
- **Unified workflow (`gpu_diag.py`):**
  1. **Capture & Scaling Floor:** `env-check`, clock-locked `nsys-capture` (`--best-of N`, CV/bimodality gate), `ncu-capture` (C++ template regex translation + auto-merge), `cost-fit` (constant vs variable ceiling + short-prompt/long-decode hardcode gate).
  2. **Micro-Arch & SASS Analysis:** `nsys`, `ncu` (including derived warp-stall `%` on Nsight Compute 2025/2026 `--set full`), `sass-stalls`, `sass-conflicts`, `sass-verify`, `audit` (0 B stack spills, Pure-INT global+SMEM FP gate, CFG-based pointer-vs-arithmetic `IMAD.WIDE/HI` & `MUFU` offload checks), `hygiene` (LOC, ASCII, `__CUDA_ARCH__`, static bans, dead `__device__`/`inline` helpers, `jscpd` clones).
  3. **100% Coverage Gate:** `triage` (`manifest` + 4-bucket conserved `headroom` + `advise` + `scaffold-response`) and fail-closed `check-coverage` (`F001..F0NN`).
  4. **Formal & Cross-Rung Verification:** `faial` (DRF/BC/UA with C++ `constexpr` AST folding & warp shims), `ptxas-matrix` (`sm_61..sm_121a` zero-spill & ELF callee classification), `sanitize` (all 4 `compute-sanitizer` tools), `diff`, `ablate`, `ledger`, `proof-packet`.

## Real Limitations

- **Linux-first:** Host profiling and environment checks rely on Linux `/proc` & `/sys` interfaces (`/proc/sys/kernel/perf_event_paranoid`, `/sys/kernel/mm/transparent_hugepage/enabled`, `/proc/self/status`) and NVIDIA Linux CLI tools.
- **Consumer `sm_89` Ada calibration bias:** Default Pure-INT rules, `VQ_MUFU` (`F2I`/`MUFU`) contention advice, `IMAD.WIDE/HI` vs `FFMA` cycle weights, and many KB speedups are tuned for consumer `sm_86`/`sm_89`/`sm_120` (half-rate INT32, 1:64 FP64, limited VRAM/TDP). Datacenter GPUs (`sm_80`, `sm_90a`, `sm_100a`) have different FP64/TMA/WGMMA/UMMA ratios; cross-rung `ptxas-matrix` still checks compilation, registers, and spills across `sm_61..sm_121a`, and `audit` thresholds can be tuned or verified with NCU/ablation proof.
- **Live profiling privileges:** `ncu-capture` and `nsys-capture --clocks` require either GPU performance counter access (`NVreg_RestrictProfilingToAdminUsers=0` or `CAP_SYS_ADMIN`/root) or passwordless `sudo -n` for `ncu` and `nvidia-smi -lgc/-rgc`. Without them, static analysis (`audit`, `hygiene`, `faial`, `ptxas-matrix`, `kb-lint`, `recipes`) and offline report parsing (`nsys`, `ncu`, `triage`) still work in full.
- **Docker dependency for formal/legacy tools:** `faial` (static DRF/BC/UA) and legacy `sm_61`/`sm_70` `ptxas-matrix` compilation require a running Docker daemon. Images are built automatically on first use from `docker/Dockerfile.*` and reused via a warm TTL pool container (`gpu_diag.py docker down` cleans up).
- **Upstream `faial-cost` limits:** `faial-cost` cannot symbolically unroll loops whose bounds depend on thread-local runtime variables or certain C++20 lambda capture initializers; in those cases, back up clean `faial --mode drf` with `sass-conflicts` and `sanitize`.
- **Non-CUDA backends:** KB recipes include cross-vendor notes, but `gpu_diag.py` automation (`nsys`/`ncu`/`ptxas-matrix`/`faial`/`sanitize`/`sass-verify`) is CUDA-specific.

## Dependencies

`scripts/gpu_diag.py` uses **Python standard library only** (zero `pip` dependencies).

| Dependency | Scope | Required? | Purpose |
| --- | --- | --- | --- |
| **Python >= 3.10** | Core CLI & tests | **Yes** | Runs `scripts/gpu_diag.py` and `scripts/test_gpu_diag.py` |
| **NVIDIA CUDA Toolkit** (`nvcc`, `cuobjdump`, `nvdisasm`, `compute-sanitizer`) | Compile, SASS & Sanitizer | For CUDA gates | `audit --binary`, `sass-verify`, `ptxas-matrix` (`sm_75+`), `sanitize` |
| **NVIDIA Driver + `nvidia-smi`** | Live GPU & clocks | For live GPU | `env-check`, GPU arch detection, `--clocks` lock/unlock |
| **Nsight Systems (`nsys`)** | Timeline capture | For `nsys*` | `nsys-capture`, `nsys`, `cost-fit`, `diff`, `triage` |
| **Nsight Compute (`ncu`)** | Kernel micro-arch | For `ncu*` | `ncu-capture`, `ncu`, `sass-stalls`, `sass-conflicts` |
| **Docker** (daemon accessible) | Containers | For `faial` & legacy `ptxas` | Auto-builds `gpu-triage-faial:2024.08`, `gpu-triage-cuda-legacy:12.4` (`sm_61`/`sm_70`), optional `gpu-triage-cuda-modern:13.4` |
| **`c++filt`** (`binutils`) | Symbol demangling | Optional | Clean C++ kernel names in `audit`/`ptxas-matrix` (graceful fallback if absent) |
| **`jscpd`** (Node/Bun CLI) | Duplicate clone gate | Optional | `hygiene --strict` copy-paste detection (bypassable via `--no-dup-check`) |
| **`ruff`** | Python static lint | Optional (dev/test) | Used by `test_57_ruff_static_analysis_gate_zero_errors` (skips if absent) |

## Automated Installation for AI Agents

An AI coding agent can install and verify this skill automatically in any workspace without modifying host Python environments.

### Option A — Install as a Git Submodule in a Project (Recommended)

```bash
# 1. Add submodule into your agent skills directory
git submodule add -b main https://github.com/ChezRD/gpu-profile-triage.git .agents/skills/gpu-profile-triage
git submodule update --init --recursive .agents/skills/gpu-profile-triage

# 2. Verify CLI, KB integrity, and host toolchain
DIAG=".agents/skills/gpu-profile-triage/scripts/gpu_diag.py"
python3 "$DIAG" kb-lint --full
python3 "$DIAG" env-check

# 3. (Optional, if Docker is available) Pre-build self-contained Faial + CUDA 12.4 legacy images
python3 "$DIAG" docker ensure faial cuda-legacy

# 4. Run self-test suite (hardware/optional-tool tests auto-detect local GPU arch and skip cleanly if absent)
python3 .agents/skills/gpu-profile-triage/scripts/test_gpu_diag.py
```

### Option B — Standalone / Global Agent Skill Install

```bash
# Clone directly into your agent's global skills folder (adjust path for your agent runtime)
SKILL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/agent-skills/gpu-profile-triage"
git clone --depth 1 https://github.com/ChezRD/gpu-profile-triage.git "$SKILL_DIR"

python3 "$SKILL_DIR/scripts/gpu_diag.py" kb-lint --full
python3 "$SKILL_DIR/scripts/gpu_diag.py" env-check
```

### Optional Host Setup for Live `ncu` & Clock Locking

If `env-check` or `ncu-capture` reports `ERR_NVGPUCTRPERM` or `sudo -n` errors:
- **Either** enable non-root GPU counters in the NVIDIA kernel module (`NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/nvidia-profiling.conf` + reboot) and pass `--no-sudo` to `ncu-capture`,
- **Or** grant passwordless `sudo -n` strictly for `ncu` and `nvidia-smi` via `/etc/sudoers.d/gpu-triage`.

To remove idle pooled Docker containers created by `faial` or `ptxas-matrix`:

```bash
python3 "$DIAG" docker down      # stop warm pool containers
python3 "$DIAG" docker prune     # also remove managed images if reclaiming disk space
```

## Repository Layout

```text
gpu-profile-triage/
├── SKILL.md                  # Agent skill entry point & mandatory 4-step workflow
├── README.md                 # Project overview, limitations, dependencies & install guide
├── LICENSE                   # MIT License
├── assets/
│   └── banner.jpg            # Repository header banner
├── docker/
│   ├── Dockerfile.faial      # Faial 2024.08 + CUDA 12.x/13.x intrinsic shims
│   ├── Dockerfile.cuda-legacy# Minimal CUDA 12.4 AOT compiler for sm_61 / sm_70
│   ├── Dockerfile.cuda-modern# Optional minimal CUDA 13.4 AOT compiler
│   └── faial_shims/          # Header shims baked into the Faial image
├── references/
│   ├── recipes-index.md      # 348-recipe structured index (WIN / CONDITIONAL / ANTI)
│   ├── recipes/              # 348 portable markdown optimization & hardware-reality cards
│   ├── diagnosis-matrix.md   # Signal-to-fix lookup & measurement traps
│   └── gpu-autonomy-and-levers.md
└── scripts/
    ├── gpu_diag.py           # Unified 29-subcommand CLI
    ├── gpu_diag_lib/         # Modular capture, docker pool, faial, ptxas, hygiene, KB search
    └── test_gpu_diag.py      # 81-test end-to-end contract & live-silicon suite
```

## License

Released under the [MIT License](LICENSE).
