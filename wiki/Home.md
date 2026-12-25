# gpu-profile-triage Wiki

Welcome to the **gpu-profile-triage** documentation wiki.

## Pages

- **[Antigravity Integration & Anti-Inaction Hooks](Antigravity-Integration.md)** — How to wire `gpu-profile-triage` into Google Antigravity (`hooks.json` + bundled `agy_triage_guard.py`) so the agent cannot skip `check-coverage`, ignore `faial`/`audit` warnings, loop blindly on CUDA edits, or stop without verifying changes. Includes a copy-paste prompt for automatic setup by your agent.
- **[SKILL.md](../SKILL.md)** — Mandatory 4-step profiling & verification workflow contract.
- **[README.md](../README.md)** — Overview, hardware calibration (`sm_89` Ada / `IMMA` Pure-INT), limitations, and dependencies.
- **[348-Recipe Index](../references/recipes-index.md)** — Full empirical GPU optimization & hardware-reality KB.
