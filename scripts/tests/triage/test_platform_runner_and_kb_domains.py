"""Unit tests for platform/capability-aware test runner and domain-sharded KB indexing/linting."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
_SKILL_DIR = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gpu_diag_lib import kb_index, kb_search, recipes_io, test_platform  # noqa: E402

DIAG = _SCRIPTS_DIR / "gpu_diag.py"
RUN_TESTS = _SCRIPTS_DIR / "run_tests.py"


class PlatformRunnerAndKbDomainsTests(unittest.TestCase):
    PLATFORM = "common"
    EXEC_TIER = "unit"
    REQUIRES_CAPS = frozenset()

    def test_01_platform_filter_aliases_and_fail_closed(self) -> None:
        self.assertEqual(test_platform.resolve_platform_filter([]), (set(test_platform.PLATFORMS), True))
        self.assertEqual(test_platform.resolve_platform_filter(["auto"]), (set(test_platform.PLATFORMS), True))
        self.assertEqual(test_platform.resolve_platform_filter(["all"]), (set(test_platform.PLATFORMS), False))
        self.assertEqual(test_platform.resolve_platform_filter(["cpu"]), ({"common"}, True))
        self.assertEqual(test_platform.resolve_platform_filter(["intel-xe", "nvidia"]), ({"xe", "cuda"}, True))
        with self.assertRaises(SystemExit):
            test_platform.resolve_platform_filter(["bogus-arch"])

    def test_02_explicit_platform_and_xe_parity_classification(self) -> None:
        class _DummyXeLive(unittest.TestCase):
            PLATFORM = "xe"
            REQUIRES_CAPS = frozenset({"xe_gpu", "xe_profilers"})

            def test_probe(self) -> None:
                pass

        tc = _DummyXeLive("test_probe")
        plat, reqs = test_platform.classify_test_platform(tc, tier="gpu", source_blob="")
        self.assertEqual(plat, "xe")
        self.assertEqual(reqs, frozenset({"xe_gpu", "xe_profilers"}))

        xe_host = dict.fromkeys(test_platform.ALL_CAPABILITIES, False)
        xe_host.update({"xe_gpu": True, "xe_profilers": True})
        self.assertEqual(test_platform.missing_capabilities(reqs, xe_host), ())

        cpu_host = dict.fromkeys(test_platform.ALL_CAPABILITIES, False)
        self.assertEqual(test_platform.missing_capabilities(reqs, cpu_host), ("xe_gpu", "xe_profilers"))

    def test_03_run_tests_list_platforms_and_xe_platform_on_simulated_no_cuda_host(self) -> None:
        env = dict(os.environ)
        env["GPU_TRIAGE_DISABLE_CAPS"] = "cuda,docker,jscpd"
        env["GPU_TRIAGE_ENABLE_CAPS"] = "xe"
        r_list = subprocess.run(
            [sys.executable, str(RUN_TESTS), "--list-platforms"],
            env=env, capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(r_list.returncode, 0, r_list.stderr)
        self.assertIn("cuda_gpu=0", r_list.stdout)
        self.assertIn("docker_daemon=0", r_list.stdout)
        self.assertIn("xe_gpu=1", r_list.stdout)
        self.assertIn("Platform x Tier matrix", r_list.stdout)

        r_xe = subprocess.run(
            [sys.executable, str(RUN_TESTS), "--platform", "xe", "-j", "2", "-q"],
            env=env, capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(r_xe.returncode, 0, f"{r_xe.stdout}\n{r_xe.stderr}")
        self.assertRegex(
            r_xe.stdout,
            r"Summary: Passed=(?:[5-9]|[1-9]\d+) / Skipped=0 / Failed=0 / Errors=0",
        )

        # Requesting --platform cuda --tier gpu on a CUDA-less host with auto-filtering exits 0 cleanly (0 runnable).
        r_cuda_none = subprocess.run(
            [sys.executable, str(RUN_TESTS), "--platform", "cuda", "--tier", "gpu"],
            env=env, capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(r_cuda_none.returncode, 0, f"{r_cuda_none.stdout}\n{r_cuda_none.stderr}")
        self.assertIn("0 runnable tests on this host", r_cuda_none.stdout)

    def test_04_kb_domains_reindex_check_and_domain_cli(self) -> None:
        cfg = kb_index.load_kb_domains_cfg(_SKILL_DIR)
        self.assertIn("intel-xe", cfg["domains_order"])
        self.assertIn("metal", cfg["domains_order"])
        self.assertGreaterEqual(len(cfg["domains_order"]), 8)

        chk = kb_index.reindex_kb(_SKILL_DIR, check_only=True)
        self.assertTrue(chk["passed"], f"KB index drifted: {chk['drift']}")
        self.assertEqual(chk["drift_count"], 0)
        self.assertGreaterEqual(chk["total_recipes"], 432)

        r_doms = subprocess.run(
            [sys.executable, str(DIAG), "recipes", "--list-domains", "--json"],
            capture_output=True, text=True, check=False, timeout=20,
        )
        self.assertEqual(r_doms.returncode, 0, r_doms.stderr)
        dom_payload = json.loads(r_doms.stdout)
        self.assertEqual(dom_payload["domain_count"], len(cfg["domains_order"]))
        dom_names = [d["domain"] for d in dom_payload["domains"]]
        self.assertEqual(dom_names, list(cfg["domains_order"]))

        # BM25 search scoped to intel-xe finds Xe1 recipes even without explicit --backend all.
        r_xe = subprocess.run(
            [sys.executable, str(DIAG), "recipes", "--domain", "intel-xe", "--search", "dpasw", "--json"],
            capture_output=True, text=True, check=False, timeout=20,
        )
        self.assertEqual(r_xe.returncode, 0, r_xe.stderr)
        xe_rows = json.loads(r_xe.stdout)["recipes"]
        self.assertTrue(xe_rows, "Expected Intel Xe recipes for --domain intel-xe --search dpasw")
        self.assertTrue(all(r["domain"] == "intel-xe" for r in xe_rows))
        self.assertIn("xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps", [r["id"] for r in xe_rows[:5]])
        self.assertIn("dpasw", xe_rows[0].get("matched_terms") or [])

        # Bare-ID --read resolves recipes living inside nested domain directories.
        docs = recipes_io.read_full_recipes(["xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps"])
        self.assertEqual(len(docs), 1)
        self.assertIn("recipes/intel-xe/xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md", docs[0]["path"])

    def test_05_kb_lint_and_reindex_fail_closed_on_domain_drift(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kb_dom_neg_") as td:
            sk = Path(td)
            (sk / "config").mkdir()
            shutil.copy2(_SKILL_DIR / "config" / "kb_domains.toml", sk / "config" / "kb_domains.toml")
            (sk / "references" / "recipes" / "gemm-quant").mkdir(parents=True)
            (sk / "references" / "recipes" / "intel-xe").mkdir(parents=True)
            # Place an intel-xe card in the wrong directory (gemm-quant) and use a bogus domain in another entry.
            (sk / "references" / "recipes" / "gemm-quant" / "xe1-misplaced.md").write_text(
                "# xe1-misplaced\n## Mechanism\nTest Xe card.\n", encoding="utf-8",
            )
            (sk / "references" / "recipes" / "intel-xe" / "xe1-bogus-dom.md").write_text(
                "# xe1-bogus-dom\n## Mechanism\nTest bogus domain.\n", encoding="utf-8",
            )
            (sk / "references" / "recipes-index.json").write_text(
                json.dumps({
                    "schema_version": 2,
                    "recipes": [
                        {
                            "id": "xe1-misplaced",
                            "domain": "intel-xe",
                            "op": "gemm.projection",
                            "bottleneck": "compute-bound",
                            "backend": "sycl,vulkan",
                            "verdict": "WIN",
                            "source": "kb",
                            "rel_path": "recipes/gemm-quant/xe1-misplaced.md",
                            "hook": "misplaced xe card",
                        },
                        {
                            "id": "xe1-bogus-dom",
                            "domain": "nonexistent-domain",
                            "op": "e2e.pipeline",
                            "bottleneck": "host-sync",
                            "backend": "sycl,vulkan",
                            "verdict": "WIN",
                            "source": "kb",
                            "rel_path": "recipes/intel-xe/xe1-bogus-dom.md",
                            "hook": "bogus domain card",
                        },
                    ],
                }),
                encoding="utf-8",
            )

            lr = kb_search.lint_kb(
                sk,
                load_recipe_index_fn=recipes_io.load_recipe_index,
                check_doc_counts=False,
                check_portability=False,
                check_dupes=False,
            )
            self.assertFalse(lr["passed"])
            joined = "\n".join(lr["errors"])
            for code in ("DOMAIN_DIR_MISMATCH", "INVALID_DOMAIN", "MISSING_DOMAIN_INDEX"):
                self.assertIn(code, joined, joined)

            chk = kb_index.reindex_kb(sk, check_only=True)
            self.assertFalse(chk["passed"])
            self.assertTrue(any("DOMAIN_PATH_DRIFT" in d for d in chk["drift"]), chk["drift"])

    def test_06_run_tests_excludes_codegen_by_default_and_enables_via_flag(self) -> None:
        r_def = subprocess.run(
            [sys.executable, str(RUN_TESTS), "--list-tiers"],
            capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(r_def.returncode, 0, r_def.stderr)
        self.assertIn("excluded_codegen=", r_def.stdout)
        self.assertIn("--codegen", r_def.stdout)

        r_cg = subprocess.run(
            [sys.executable, str(RUN_TESTS), "--list-tiers", "--codegen"],
            capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(r_cg.returncode, 0, r_cg.stderr)
        self.assertNotIn("excluded_codegen=", r_cg.stdout)

        import re
        m_def = re.search(r"TOTAL\s+\(\s*\d+/\s*(\d+)\s+runnable\)\s*\|\s*excluded_codegen=(\d+)", r_def.stdout)
        m_cg = re.search(r"TOTAL\s+\(\s*\d+/\s*(\d+)\s+runnable\)", r_cg.stdout)
        self.assertIsNotNone(m_def, r_def.stdout)
        self.assertIsNotNone(m_cg, r_cg.stdout)
        base_total = int(m_def.group(1))
        ex_cg = int(m_def.group(2))
        cg_total = int(m_cg.group(1))
        self.assertGreater(ex_cg, 0)
        self.assertEqual(base_total + ex_cg, cg_total)

        # Explicit `-g codegen` automatically enables codegen tests without requiring `--codegen`.
        r_grp = subprocess.run(
            [sys.executable, str(RUN_TESTS), "--list-tiers", "-g", "codegen"],
            capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(r_grp.returncode, 0, r_grp.stderr)
        self.assertNotIn("excluded_codegen=", r_grp.stdout)
        m_grp = re.search(r"TOTAL\s+\(\s*\d+/\s*(\d+)\s+runnable\)", r_grp.stdout)
        self.assertIsNotNone(m_grp, r_grp.stdout)
        self.assertGreater(int(m_grp.group(1)), 0)


if __name__ == "__main__":
    unittest.main()
