"""Shared fixtures and guard invoker for test_cli_ux_and_sass_inspect.py."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from ..fixtures import load_fixture
from ..helpers import SCRIPTS_DIR

GUARD_PY = SCRIPTS_DIR / "agy_triage_guard.py"


SAMPLE_RESOURCE_USAGE = load_fixture("hygiene/cli_common/module.txt")

SAMPLE_SASS = load_fixture("hygiene/cli_common/module_02.sass")


def _invoke_guard(payload: dict) -> dict:
    """Invoke `agy_triage_guard.py` via its documented stdin/stdout protojson contract."""
    res = subprocess.run(
        [sys.executable, str(GUARD_PY)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"agy_triage_guard.py exited {res.returncode}: {res.stderr}")
    return json.loads(res.stdout.strip())


def _write_transcript_cmd_output(transcript_path: Path, step_idx: int, output_text: str) -> None:
    """Write a minimal Antigravity transcript JSONL record (`step_index` + `content`) read by `agy_triage_guard.py`."""
    rec = {
        "step_index": step_idx,
        "type": "RUN_COMMAND",
        "content": output_text,
    }
    with transcript_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")

