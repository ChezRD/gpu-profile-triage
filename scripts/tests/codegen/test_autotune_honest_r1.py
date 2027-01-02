"""Honest real-hardware autotune tests: L2 flush, Stage-1+Stage-2 _reduce timing, lifted clamps, and '*' cache keys."""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_autotune import (  # noqa: E402
    _measure_role_variants_gpu,
    _scalar_arg_expr,
    autotune_bundle,
)
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402

RUNNER_TMPL = SKILL_DIR / "templates" / "backends" / "cuda" / "runtime" / "autotune_runner.cu.tmpl"


class AutotuneHonestR1Tests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _bdir: Path | None = None
    _cache_p: Path | None = None
    _manifest: dict | None = None
    _live_res: dict | None = None
    _live_sm_count: int = 0

    @classmethod
    def _ensure_live_bundle_autotune(cls) -> tuple[Path, Path, dict, dict]:
        if cls._live_res is not None and cls._bdir and cls._cache_p and cls._manifest:
            return cls._bdir, cls._cache_p, cls._manifest, cls._live_res
        if not shutil.which("nvcc"):
            raise unittest.SkipTest("nvcc required for live GPU autotune tests")
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise unittest.SkipTest("live sm_89+ GPU required for r2b_ada autotune tests")
        cls._live_sm_count = int(dev["sm_count"])
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_autotune_honest_")
        root = Path(cls._tmp.name)
        bdir = root / "llm_r2b"
        cache_p = root / "autotune_cache.json"
        emit_multirung_bundle(
            out_dir=bdir,
            rungs="r2b_ada",
            profile="llm_dense",
            variants="regime",
            verify=False,
        )
        man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
        res = autotune_bundle(
            bdir,
            rung="r2b_ada",
            rounds=2,
            m_dim=64,
            n_dim=1024,
            k_dim=1024,
            sm_count=cls._live_sm_count,
            cache_path=cache_p,
        )
        cls._bdir = bdir
        cls._cache_p = cache_p
        cls._manifest = man
        cls._live_res = res
        return bdir, cache_p, man, res

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def test_01_runner_template_includes_l2_flush_and_reduce_hook(self) -> None:
        """Template flushes >= max(32 MiB, 2*L2) before timed bracket, pairs Stage-2 _reduce, and lifts clamps."""
        tmpl = RUNNER_TMPL.read_text(encoding="utf-8")
        # M1: L2 query + >= 32 MiB / 2x L2 flush kernel before cudaEventRecord(e0)
        self.assertIn("cudaDevAttrL2CacheSize", tmpl)
        self.assertIn("k_l2_flush", tmpl)
        self.assertIn("32ULL * 1024ULL * 1024ULL", tmpl)
        self.assertIn("2ULL * (unsigned long long)l2_bytes", tmpl)
        e0_pos = tmpl.find("cudaEventRecord(e0)")
        e1_pos = tmpl.find("cudaEventRecord(e1)")
        self.assertGreater(e0_pos, 0)
        self.assertGreater(e1_pos, e0_pos)
        flush_call_pos = tmpl.rfind("k_l2_flush<<<", 0, e0_pos)
        self.assertGreater(flush_call_pos, 0, "k_l2_flush must be launched before cudaEventRecord(e0)")
        bracket = tmpl[e0_pos:e1_pos]
        # M2: Stage-2 _reduce launch must sit inside the same e0..e1 bracket
        self.assertIn("reduce_funcs", tmpl)
        self.assertIn("rkparams", tmpl)
        self.assertIn("reduce_funcs[vi]", bracket)
        self.assertIn("rkparams[vi]", bracket)
        self.assertIn("cuLaunchKernel(funcs[vi]", bracket)

        # Lifted clamps in _scalar_arg_expr
        _, d4096 = _scalar_arg_expr({"name": "d_dim", "c_type": "int"}, m_dim=64, n_dim=4096, k_dim=4096)
        self.assertEqual(d4096, "4096")
        _, s2048 = _scalar_arg_expr({"name": "seq_len", "c_type": "int"}, m_dim=2048, n_dim=4096, k_dim=4096)
        self.assertEqual(s2048, "2048")
        _, s4096 = _scalar_arg_expr({"name": "seq_len", "c_type": "int"}, m_dim=8192, n_dim=4096, k_dim=4096)
        self.assertEqual(s4096, "4096")
        _, split_sz = _scalar_arg_expr({"name": "split_size_tok", "c_type": "int"}, m_dim=256, n_dim=1024, k_dim=1024, split_k=4)
        self.assertEqual(split_sz, "64")

        # Live GPU flags on 2-stage and 1-stage roles
        bdir, _cache_p, man, res = self._ensure_live_bundle_autotune()
        self.assertTrue(res["passed"])
        for role_2s in ("attn_decode", "proj_splitk"):
            rr = res["roles"][role_2s]
            self.assertIs(rr["l2_flush_enabled"], True, f"{role_2s} missing l2_flush_enabled=True: {rr}")
            self.assertIs(rr["timed_two_stage"], True, f"{role_2s} missing timed_two_stage=True: {rr}")
        self.assertIs(res["roles"]["proj"]["l2_flush_enabled"], True)
        self.assertIs(res["roles"]["proj"]["timed_two_stage"], False)

        # Fail-closed when a variant claims a missing two_stage_reduce_symbol
        bad_vars = [dict(v) for v in man["rungs"]["r2b_ada"]["role_tables"]["attn_decode"]["variants"]]
        bad_vars[0]["two_stage_reduce_symbol"] = "k_nonexistent_reduce_sym"
        role_spec = man["roles_spec"]["attn_decode"]
        got_t, err = _measure_role_variants_gpu(
            bdir,
            anchor_sm="sm_89",
            target_sm_num=89,
            variants=bad_vars,
            c_abi_params=list(role_spec.get("c_abi_params") or []),
            schedule=[[v["symbol"] for v in bad_vars]],
            m_dim=64,
            n_dim=1024,
            k_dim=1024,
            sm_count=self._live_sm_count,
            role_op=str(role_spec.get("op") or ""),
        )
        self.assertIsNone(got_t)
        self.assertTrue(err and err.startswith("missing_reduce_abi:"), f"Expected missing_reduce_abi error, got {err}")

    def test_02_autotune_emits_exact_and_wildcard_star_cache_entries(self) -> None:
        """Cache writes both exact shape_key and '*' wildcard entries, evicts stale wildcards, and hits on re-run."""
        with tempfile.TemporaryDirectory(prefix="cg_autotune_cache_r1_") as td:
            root = Path(td)
            bdir = root / "imma_b"
            cache_p = root / "autotune_cache.json"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                op="imma",
                quant="int4_g128",
                variants="regime",
                verify=False,
            )
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            rtab = man["rungs"]["r2b_ada"]["role_tables"]["imma"]
            tsha = str(rtab["table_sha256"])
            syms = [str(v["symbol"]) for v in rtab["variants"]]
            self.assertGreaterEqual(len(syms), 2)
            fastest = syms[-1]
            fake_t = {s: [5.0 + idx, 5.1 + idx] for idx, s in enumerate(syms)}
            fake_t[fastest] = [0.75, 0.80]

            # Dry run must report honest False flags and write no cache file
            r_dry = autotune_bundle(
                bdir, rung="r2b_ada", m_dim=128, n_dim=4096, k_dim=4096, sm_count=34, cache_path=cache_p, dry_run=True
            )
            self.assertFalse(cache_p.exists())
            self.assertIs(r_dry["roles"]["imma"]["l2_flush_enabled"], False)
            self.assertIs(r_dry["roles"]["imma"]["timed_two_stage"], False)

            # Seed stale exact & wildcard entries to prove both get cleaned up
            shape_key = "M128_N4096_K4096_SM34"
            stale_exact = f"r2b_ada::imma::{'0' * 64}::{shape_key}"
            stale_wild = f"r2b_ada::imma::{'0' * 64}::*"
            cache_p.write_text(
                json.dumps(
                    {
                        "schema": "cg_autotune_cache_v1",
                        "entries": {
                            stale_exact: {"table_sha256": "0" * 64, "shape_key": shape_key, "winner_symbol": "stale_ex"},
                            stale_wild: {"table_sha256": "0" * 64, "shape_key": "*", "winner_symbol": "stale_wc"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            r_ab = autotune_bundle(
                bdir,
                rung="r2b_ada",
                rounds=2,
                m_dim=128,
                n_dim=4096,
                k_dim=4096,
                sm_count=34,
                cache_path=cache_p,
                timings_ms=fake_t,
            )
            self.assertTrue(r_ab["passed"])
            self.assertEqual(r_ab["roles"]["imma"]["source"], "mirrored_ab")
            self.assertEqual(r_ab["roles"]["imma"]["winner_symbol"], fastest)
            self.assertIs(r_ab["roles"]["imma"]["l2_flush_enabled"], False)

            c_obj = json.loads(cache_p.read_text(encoding="utf-8"))
            self.assertEqual(c_obj["schema"], "cg_autotune_cache_v1")
            entries = c_obj["entries"]
            exact_key = f"r2b_ada::imma::{tsha}::{shape_key}"
            bkt_key = f"r2b_ada::imma::{tsha}::B_M65_256_SM34"
            wild_key = f"r2b_ada::imma::{tsha}::*"
            self.assertIn(exact_key, entries)
            self.assertIn(bkt_key, entries)
            self.assertNotIn(wild_key, entries)
            self.assertNotIn(stale_exact, entries)
            self.assertNotIn(stale_wild, entries)
            self.assertEqual(entries[exact_key]["shape_key"], shape_key)
            self.assertEqual(entries[exact_key]["winner_symbol"], fastest)
            self.assertEqual(entries[exact_key]["table_sha256"], tsha)
            self.assertEqual(entries[bkt_key]["shape_key"], "B_M65_256_SM34")
            self.assertEqual(entries[bkt_key]["winner_symbol"], fastest)
            self.assertEqual(entries[bkt_key]["table_sha256"], tsha)

            # Immediate re-run hits cache
            r_hit = autotune_bundle(
                bdir, rung="r2b_ada", m_dim=128, n_dim=4096, k_dim=4096, sm_count=34, cache_path=cache_p
            )
            self.assertEqual(r_hit["cache_hits"], 1)
            self.assertEqual(r_hit["roles"]["imma"]["source"], "cache_hit")
            self.assertEqual(r_hit["roles"]["imma"]["winner_symbol"], fastest)

    def test_03_live_gpu_autotune_splitkv_and_gemv_mirrored_ab(self) -> None:
        """Live RTX 4060 Ti autotune resolves attn_decode, proj_decode, proj, and proj_splitk via mirrored_ab."""
        _bdir, cache_p, _man, res = self._ensure_live_bundle_autotune()
        self.assertTrue(res["passed"])
        c_obj = json.loads(cache_p.read_text(encoding="utf-8"))
        self.assertEqual(c_obj["schema"], "cg_autotune_cache_v1")
        entries = c_obj["entries"]
        shape_key = res["shape_key"]
        for role in ("attn_decode", "proj_decode", "proj", "proj_splitk"):
            rr = res["roles"][role]
            self.assertEqual(rr["source"], "mirrored_ab", f"{role} fell back: {rr}")
            self.assertIs(rr["l2_flush_enabled"], True, f"{role} missing l2_flush_enabled=True")
            self.assertEqual(rr["schedule"][0], list(reversed(rr["schedule"][1])))
            meds = rr["median_ms"]
            self.assertGreaterEqual(len(meds), 2, f"{role} expected >=2 timed variants, got {meds}")
            self.assertIn(rr["winner_symbol"], meds)
            for sym, val in meds.items():
                self.assertTrue(math.isfinite(val) and val > 0.0, f"{role}/{sym} invalid median_ms={val}")
            tsha = rr["table_sha256"]
            self.assertIn(f"r2b_ada::{role}::{tsha}::{shape_key}", entries)
            if role in ("attn_decode", "proj_decode"):
                self.assertIn(f"r2b_ada::{role}::{tsha}::*", entries)
                self.assertEqual(entries[f"r2b_ada::{role}::{tsha}::*"]["shape_key"], "*")
            else:
                self.assertNotIn(f"r2b_ada::{role}::{tsha}::*", entries)
                self.assertIn(f"r2b_ada::{role}::{tsha}::B_M17_64_SM{self._live_sm_count}", entries)
        self.assertIs(res["roles"]["attn_decode"]["timed_two_stage"], True)
        self.assertIs(res["roles"]["proj_splitk"]["timed_two_stage"], True)


if __name__ == "__main__":
    unittest.main()
