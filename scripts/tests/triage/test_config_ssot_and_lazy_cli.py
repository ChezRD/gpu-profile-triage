"""Contract tests for TOML SSoT validators (Waves 1-3 + Xe) and `gpu_diag.py` lazy CLI dispatch.

Contract:
- `scripts/gpu_diag_lib/config_loader.py`: `validate_skill_configs(skill_dir)` must fail closed
  (`CONFIG_SSOT_INVALID`) on schema drift, bad regexes, duplicate IDs/codes, invalid severities,
  or missing Dockerfiles across `kb_signal_pairs.toml`, `docker_images.toml`, `triage_xe_rules.toml`,
  `xe/audit_checks.toml`, and `xe/profiler_rules.toml`.
- `scripts/gpu_diag.py`: every `cli_parser` subcommand maps to an importable handler in `_HANDLER_SPECS`,
  every `__all__` export resolves, and non-codegen commands never eagerly import `codegen_tool`/`codegen_bench`.
"""
from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import cli_parser, config_loader  # noqa: E402

SKILL_ROOT = config_loader.SKILL_ROOT


def _copy_skill_configs(dst: Path) -> Path:
    shutil.copytree(SKILL_ROOT / "config", dst / "config")
    shutil.copytree(SKILL_ROOT / "docker", dst / "docker")
    return dst


class ConfigSsotAndLazyCliTests(unittest.TestCase):
    def test_01_live_skill_configs_pass_validation_cleanly(self) -> None:
        errs = config_loader.validate_skill_configs(SKILL_ROOT)
        self.assertEqual(errs, [], f"Unexpected live config validation errors: {errs}")

    def test_02_kb_signal_pairs_invalid_schema_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _copy_skill_configs(Path(td))
            cfg_p = root / "config" / "kb_signal_pairs.toml"
            cfg_p.write_text(
                'schema_version = 99\n'
                '[bottleneck_aliases]\ngroups = []\n'
                '[signals.BAD_SIG]\nanti = ""\nwin = ""\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            joined = "\n".join(errs)
            self.assertIn("kb_signal_pairs.toml", joined)
            self.assertIn("schema_version", joined)
            self.assertIn("BAD_SIG", joined)

    def test_03_docker_images_missing_dockerfile_and_bad_mode_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _copy_skill_configs(Path(td))
            cfg_p = root / "config" / "docker_images.toml"
            cfg_p.write_text(
                'schema_version = 1\n'
                '[defaults]\n'
                'managed_label_key = ""\n'
                'valid_reuse_modes = []\n'
                '[images.faial]\n'
                'target = "faial"\n'
                'dockerfile = "Dockerfile.does_not_exist"\n'
                'extra_hash_paths = []\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            joined = "\n".join(errs)
            self.assertIn("docker_images.toml", joined)
            self.assertIn("Dockerfile.does_not_exist", joined)

    def test_04_triage_xe_rules_invalid_severity_and_duplicate_code_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _copy_skill_configs(Path(td))
            cfg_p = root / "config" / "triage_xe_rules.toml"
            cfg_p.write_text(
                'schema_version = 1\n'
                '[[xe_isa_findings]]\n'
                'audit_key = "xe_bad"\n'
                'category = "AUDIT_XE_BAD"\n'
                'severity = "CRITICAL"\n'
                'evidence_key = "invalid_key"\n'
                'title_template = "bad {n}"\n'
                '[[xe_source_trap_findings]]\n'
                'code = "DUP_CODE"\n'
                'category = "AUDIT_XE_DUP1"\n'
                'severity = "HIGH"\n'
                'title_template = "dup {n} {loc}"\n'
                '[[xe_source_trap_findings]]\n'
                'code = "DUP_CODE"\n'
                'category = "AUDIT_XE_DUP2"\n'
                'severity = "HIGH"\n'
                'title_template = "dup {n} {loc}"\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            joined = "\n".join(errs)
            self.assertIn("triage_xe_rules.toml", joined)
            self.assertIn("CRITICAL", joined)
            self.assertIn("DUP_CODE", joined)

    def test_05_xe_audit_checks_and_profiler_rules_invalid_schema_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _copy_skill_configs(Path(td))
            (root / "config" / "xe" / "audit_checks.toml").write_text(
                'schema_version = 1\n'
                '[opencl_xmx]\nint_dtypes = ["i8"]\nxe2_only_dtypes = ["tf32"]\n[opencl_xmx.a_elem_bits]\ni8 = 8\n'
                '[sanitize]\nerror_regex = "[unclosed"\n'
                '[[isa_checks]]\nid = ""\nresult_key = "x"\n'
                '[[source_traps]]\ncode = "BAD_RE"\nline_regex = "[unclosed"\nadvice = "x"\n',
                encoding="utf-8",
            )
            (root / "config" / "xe" / "profiler_rules.toml").write_text(
                'schema_version = 2\n[sysfs]\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            joined = "\n".join(errs)
            self.assertIn("xe/audit_checks.toml", joined)
            self.assertIn("BAD_RE", joined)
            self.assertIn("xe/profiler_rules.toml", joined)

    def test_06_gpu_diag_lazy_cli_covers_all_subcommands_and_skips_eager_codegen_import(self) -> None:
        import gpu_diag

        # 1) Every __all__ symbol resolves cleanly
        for sym in gpu_diag.__all__:
            self.assertTrue(callable(getattr(gpu_diag, sym)), f"gpu_diag.__all__ symbol `{sym}` not callable")

        # 2) Every subcommand registered in cli_parser exists in _HANDLER_SPECS and imports cleanly
        ap = cli_parser.build_arg_parser()
        subcmds: set[str] = set()
        for act in ap._actions:
            if isinstance(act, argparse._SubParsersAction):
                subcmds.update(act.choices.keys())
        self.assertGreaterEqual(len(subcmds), 40)
        missing = sorted(subcmds - set(gpu_diag._HANDLER_SPECS.keys()))
        self.assertEqual(missing, [], f"Subcommands missing from gpu_diag._HANDLER_SPECS: {missing}")

        for cmd, (mod_name, fn_name) in sorted(gpu_diag._HANDLER_SPECS.items()):
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, fn_name, None)
            self.assertTrue(callable(fn), f"Handler for `{cmd}` ({mod_name}.{fn_name}) not callable")

        # 3) Fresh subprocess running Xe/KB path MUST NOT import CUDA codegen_tool / codegen_bench
        probe = (
            f"import sys; sys.path.insert(0, {_SCRIPTS_DIR!r}); "
            "import gpu_diag; "
            "sys.argv = ['gpu_diag.py', 'xe-predict', '--caps-only', '--archs', 'acm-g10', '--json']; "
            "rc = gpu_diag.main(); "
            "assert rc == 0, f'rc={rc}'; "
            "assert 'gpu_diag_lib.codegen_tool' not in sys.modules, 'eager codegen_tool import!'; "
            "assert 'gpu_diag_lib.codegen_bench' not in sys.modules, 'eager codegen_bench import!'; "
            "print('LAZY_XE_OK')"
        )
        res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False, timeout=20)
        self.assertEqual(res.returncode, 0, f"Subprocess failed: stdout={res.stdout}\nstderr={res.stderr}")
        self.assertIn("LAZY_XE_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
