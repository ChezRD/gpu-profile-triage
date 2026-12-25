# Antigravity Integration & Anti-Inaction Hooks

Instructions in `SKILL.md` are soft guidance — under long contexts, compaction, or tight loops, coding agents still skip `check-coverage`, edit `.cu` files blindly, or ignore `EXIT 2 [AUDIT_WARNINGS]` and `faial` warnings.

Antigravity **lifecycle hooks** (`hooks.json`) turn those rules into **hard mechanical gates** that physically block unverified edits (`PreToolUse` → `"deny"`) and prevent the agent from ending a turn before verification passes (`Stop` → `"continue"`).

---

## What the Bundled Guard Blocks

This repository ships a standalone, zero-dependency hook script: [`scripts/agy_triage_guard.py`](../scripts/agy_triage_guard.py).

| Lifecycle Event | Gate | What It Blocks | How the Agent Unblocks It |
| --- | --- | --- | --- |
| **`PreToolUse`** | **100% Coverage Gate** | Editing `.cu`/`.cuh` while a `triage`/`manifest` has open findings | Fill every `F001..F0NN` disposition and pass `gpu_diag.py check-coverage` |
| **`PreToolUse`** | **2-Edit Blind-Loop Stop-Loss** | 3rd consecutive edit to the same `.cu`/`.cuh` without inspection | Run `gpu_diag.py` (`audit`, `ptxas-matrix`, `faial`, `ncu-capture`, `sanitize`) or `cuobjdump`/`nvdisasm` |
| **`PreToolUse`** | **Post-Compaction Re-Read** | Editing CUDA code after context compaction without refreshing rules | Call `read_file` on `SKILL.md` in full |
| **`PreToolUse`** | **Pure-INT Guard** *(opt-in)* | Unannotated `cudaMalloc(..., sizeof(half))` or `__shared__ half` | Enable via `GPU_TRIAGE_PURE_INT_GUARD=1`; keep Pure-INT buffers |
| **`Stop`** | **Unverified CUDA Edit** | Stopping a turn right after editing `.cu`/`.cuh` with no check | Run passing `gpu_diag.py` gate or test suite |
| **`Stop`** | **Unverified `__shared__` + `__syncthreads()`** | Stopping without DRF/BC proof on shared-memory sync kernels | Pass `gpu_diag.py faial <file> --mode all` (or 4/4 `sanitize` fallback) |
| **`Stop`** | **Ignored Warnings** | Stopping with open `faial WARNING:` or `EXIT 2 [AUDIT_WARNINGS]` | Fix SASS/source until clean `exit 0`, or close via `triage` + `check-coverage` |

> [!NOTE]
> The `Stop` hook automatically yields when background tasks are still running (`fullyIdle: false`) and caps continuations at `3` per turn (`GPU_TRIAGE_MAX_STOP_BLOCKS=3`) so it never causes infinite loops.

---

## Option 1 — Ask Your Antigravity Agent to Install Everything Automatically

Copy and send this prompt directly to your Antigravity agent inside your project workspace:

> **Prompt to paste into Antigravity:**
>
> ```text
> Install `gpu-profile-triage` and its Antigravity anti-inaction hooks in this workspace:
> 1. Add https://github.com/ChezRD/gpu-profile-triage.git as a git submodule at `.agents/skills/gpu-profile-triage` (branch `main`) and initialize it.
> 2. Register `.agents/skills/gpu-profile-triage/scripts/agy_triage_guard.py` in `.agents/hooks.json` (merge without overwriting existing hooks) for `PreToolUse` (`edit_file|write_file`), `PostToolUse` (`read_file|edit_file|write_file|run_command`), `PreInvocation`, and `Stop`.
> 3. Run `python3 .agents/skills/gpu-profile-triage/scripts/gpu_diag.py kb-lint --full`, `env-check`, and `test_gpu_diag.py -k test_81` to verify both the skill and the hooks work.
> ```

---

## Option 2 — Manual Setup (Workspace or Global)

### Step 1. Add the Skill Submodule

```bash
git submodule add -b main https://github.com/ChezRD/gpu-profile-triage.git .agents/skills/gpu-profile-triage
git submodule update --init --recursive .agents/skills/gpu-profile-triage
```

### Step 2. Register Hooks in `.agents/hooks.json` (Project-Scoped, Recommended)

Antigravity automatically discovers `.agents/hooks.json` at your repository root and runs hook commands with the working directory set to `.agents/`.

Create or merge into **`.agents/hooks.json`**:

```json
{
  "gpu-profile-triage-guard": {
    "enabled": true,
    "PreToolUse": [
      {
        "matcher": "edit_file|write_file",
        "hooks": [
          {
            "type": "command",
            "command": "python3 ./skills/gpu-profile-triage/scripts/agy_triage_guard.py",
            "timeout": 10
          }
        ]
      }
    ],
    "PostToolUse": [
      {
        "matcher": "read_file|edit_file|write_file|run_command",
        "hooks": [
          {
            "type": "command",
            "command": "python3 ./skills/gpu-profile-triage/scripts/agy_triage_guard.py",
            "timeout": 10
          }
        ]
      }
    ],
    "PreInvocation": [
      {
        "type": "command",
        "command": "python3 ./skills/gpu-profile-triage/scripts/agy_triage_guard.py",
        "timeout": 10
      }
    ],
    "Stop": [
      {
        "type": "command",
        "command": "python3 ./skills/gpu-profile-triage/scripts/agy_triage_guard.py",
        "timeout": 10
      }
    ]
  }
}
```

<details>
<summary><b>Global install across all workspaces (~/.gemini/config/hooks.json)</b></summary>

1. Clone the skill into `~/.gemini/config/skills/gpu-profile-triage`:

```bash
git clone --depth 1 https://github.com/ChezRD/gpu-profile-triage.git ~/.gemini/config/skills/gpu-profile-triage
```

2. Add the same `"gpu-profile-triage-guard"` block to **`~/.gemini/config/hooks.json`** (Antigravity sets cwd to `~/.gemini/config/`, so `./skills/gpu-profile-triage/scripts/agy_triage_guard.py` resolves identically!).

</details>

<details>
<summary><b>Tuning guard thresholds via environment variables</b></summary>

Prefix the `command` in `hooks.json` with any override you need:

| Variable | Default | Effect |
| --- | --- | --- |
| `GPU_TRIAGE_MAX_BLIND_EDITS` | `2` | Max consecutive edits to one `.cu`/`.cuh` before requiring profiler/SASS inspection (`0` disables) |
| `GPU_TRIAGE_MAX_STOP_BLOCKS` | `3` | Max `Stop` continuations per turn |
| `GPU_TRIAGE_PURE_INT_GUARD` | `0` | Set `1` to deny unannotated `sizeof(half)` `cudaMalloc` or `__shared__ half` edits in `PreToolUse` |

Example enabling the strict Pure-INT edit guard:

```json
"command": "GPU_TRIAGE_PURE_INT_GUARD=1 python3 ./skills/gpu-profile-triage/scripts/agy_triage_guard.py"
```

</details>

---

## Step 3. Verify the Hooks Work

Run the built-in contract test (exercises `PreToolUse`, `PostToolUse`, `PreInvocation`, and `Stop` via real stdin/stdout protojson payloads):

```bash
python3 .agents/skills/gpu-profile-triage/scripts/test_gpu_diag.py -k test_81 -v
```

Or smoke-test the `Stop` gate directly from a shell:

```bash
printf '{"hookEventName":"Stop","terminationReason":"NO_TOOL_CALL","fullyIdle":true,"artifactDirectoryPath":"/tmp/test_agy_guard"}' \
  | python3 .agents/skills/gpu-profile-triage/scripts/agy_triage_guard.py
# Clean state prints: {}
```

---

## Troubleshooting

- **Hook does not fire:** Check that `"enabled": true` is set, the file is valid JSON, and the path relative to `.agents/` (`./skills/gpu-profile-triage/scripts/agy_triage_guard.py`) exists.
- **Hook silently fails open:** Antigravity fails open on non-zero exit codes or malformed stdout JSON. Run `python3 ./skills/gpu-profile-triage/scripts/agy_triage_guard.py <<< '{}'` from `.agents/` and confirm it prints `{}` with `exit 0`.
- **Temporarily bypassing a stuck state:** Remove `<artifactDirectoryPath>/scratch/.gpu_triage_guard_state.json` or set `"enabled": false` in `hooks.json`.
