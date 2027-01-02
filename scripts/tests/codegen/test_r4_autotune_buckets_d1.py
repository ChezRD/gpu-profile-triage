"""Round-4 D1.3 tests: bucketed multi-shape autotune cache, gemv grid sizing, clock-lock probe, and NaN/Inf sanity."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib import codegen_autotune  # noqa: E402
from gpu_diag_lib.codegen_autotune import (  # noqa: E402
    _non_gemm_grid,
    autotune_bundle,
)
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import compute_table_sha256  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402


def _make_synthetic_sanity_bundle(root: Path, *, name: str, cu_src: str, sym_a: str, sym_b: str) -> Path:
    bdir = root / name
    common_dir = bdir / "common"
    kern_dir = bdir / "r2b_ada"
    common_dir.mkdir(parents=True, exist_ok=True)
    kern_dir.mkdir(parents=True, exist_ok=True)
    api_h = common_dir / "cg_bundle_api.h"
    api_h.write_text("#pragma once\n", encoding="utf-8")
    api_sha = hashlib.sha256(api_h.read_bytes()).hexdigest()
    cu_rel = "r2b_ada/sanity_pair.cu"
    (bdir / cu_rel).write_text(cu_src, encoding="utf-8")
    variants = [
        {
            "symbol": sym_a,
            "path": cu_rel,
            "tile": {"bm": 0, "bn": 0, "bk": 0, "stages": 0, "split_k": 1},
            "launch": {
                "threads_per_cta": 128,
                "min_blocks_per_sm": 1,
                "max_regs": 0,
                "static_smem_bytes": 0,
                "dyn_smem_bytes": 0,
            },
        },
        {
            "symbol": sym_b,
            "path": cu_rel,
            "tile": {"bm": 0, "bn": 0, "bk": 0, "stages": 0, "split_k": 1},
            "launch": {
                "threads_per_cta": 256,
                "min_blocks_per_sm": 1,
                "max_regs": 0,
                "static_smem_bytes": 0,
                "dyn_smem_bytes": 0,
            },
        },
    ]
    manifest = {
        "common": {"bundle_api_sha256": api_sha},
        "emitted_rungs": ["r2b_ada"],
        "default_rung": "r2b_ada",
        "roles_spec": {
            "sanity_role": {
                "op": "custom_vec",
                "c_abi_params": [
                    {"name": "x", "c_type": "const float*", "kind": "dev_ptr"},
                    {"name": "d_out", "c_type": "float*", "kind": "dev_ptr"},
                    {"name": "n", "c_type": "int", "kind": "scalar"},
                ],
            }
        },
        "rungs": {
            "r2b_ada": {
                "anchor_sm": "sm_89",
                "role_tables": {
                    "sanity_role": {
                        "variants": variants,
                        "table_sha256": compute_table_sha256(variants),
                    }
                },
            }
        },
    }
    (bdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bdir


class AutotuneBucketsD1Tests(unittest.TestCase):
    def test_m_regime_bucket_boundaries_and_bucket_shape_key(self) -> None:
        m_regime_bucket = codegen_autotune.m_regime_bucket
        bucket_shape_key = codegen_autotune.bucket_shape_key
        expected = [
            (0, "M1"),
            (1, "M1"),
            (2, "M2_16"),
            (16, "M2_16"),
            (17, "M17_64"),
            (64, "M17_64"),
            (65, "M65_256"),
            (256, "M65_256"),
            (257, "M257P"),
            (4096, "M257P"),
        ]
        for m_dim, exp_bucket in expected:
            self.assertEqual(m_regime_bucket(m_dim), exp_bucket, f"m_dim={m_dim}")
        self.assertEqual(bucket_shape_key(1, 34), "B_M1_SM34")
        self.assertEqual(bucket_shape_key(64, 34), "B_M17_64_SM34")
        self.assertEqual(bucket_shape_key(257, 132), "B_M257P_SM132")

    def test_multishape_sequential_tune_preserves_wildcard_and_evicts_stale(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_r4_bucket_") as td:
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
            sym_m1 = syms[0]
            sym_m64 = syms[-1]
            self.assertNotEqual(sym_m1, sym_m64)

            stale_sha = "0" * 64
            sk_m1 = "M1_N4096_K4096_SM34"
            sk_m64 = "M64_N4096_K4096_SM34"
            bk_m1 = "B_M1_SM34"
            bk_m64 = "B_M17_64_SM34"
            stale_exact = f"r2b_ada::imma::{stale_sha}::{sk_m1}"
            stale_bkt_m1 = f"r2b_ada::imma::{stale_sha}::{bk_m1}"
            stale_bkt_m64 = f"r2b_ada::imma::{stale_sha}::{bk_m64}"
            stale_wild = f"r2b_ada::imma::{stale_sha}::*"
            cache_p.write_text(
                json.dumps(
                    {
                        "schema": "cg_autotune_cache_v1",
                        "entries": {
                            stale_exact: {"table_sha256": stale_sha, "shape_key": sk_m1, "winner_symbol": "old_ex"},
                            stale_bkt_m1: {"table_sha256": stale_sha, "shape_key": bk_m1, "winner_symbol": "old_b1"},
                            stale_bkt_m64: {"table_sha256": stale_sha, "shape_key": bk_m64, "winner_symbol": "old_b64"},
                            stale_wild: {"table_sha256": stale_sha, "shape_key": "*", "winner_symbol": "old_wc"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            t_m1 = {s: [5.0 + i, 5.1 + i] for i, s in enumerate(syms)}
            t_m1[sym_m1] = [0.20, 0.22]
            r_m1 = autotune_bundle(
                bdir,
                rung="r2b_ada",
                rounds=2,
                m_dim=1,
                n_dim=4096,
                k_dim=4096,
                sm_count=34,
                cache_path=cache_p,
                timings_ms=t_m1,
            )
            self.assertEqual(r_m1["roles"]["imma"]["winner_symbol"], sym_m1)
            self.assertEqual(r_m1["bucket_key"], bk_m1)

            c1 = json.loads(cache_p.read_text(encoding="utf-8"))["entries"]
            for stale_k in (stale_exact, stale_bkt_m1, stale_bkt_m64, stale_wild):
                self.assertNotIn(stale_k, c1, f"stale entry survived: {stale_k}")
            wild_key = f"r2b_ada::imma::{tsha}::*"
            self.assertEqual(c1[f"r2b_ada::imma::{tsha}::{sk_m1}"]["winner_symbol"], sym_m1)
            self.assertEqual(c1[f"r2b_ada::imma::{tsha}::{bk_m1}"]["winner_symbol"], sym_m1)
            self.assertEqual(c1[f"r2b_ada::imma::{tsha}::{bk_m1}"]["shape_key"], bk_m1)
            self.assertNotIn(wild_key, c1, "multi-regime imma must not emit '*' wildcard")

            t_m64 = {s: [5.0 + i, 5.1 + i] for i, s in enumerate(syms)}
            t_m64[sym_m64] = [0.30, 0.31]
            r_m64 = autotune_bundle(
                bdir,
                rung="r2b_ada",
                rounds=2,
                m_dim=64,
                n_dim=4096,
                k_dim=4096,
                sm_count=34,
                cache_path=cache_p,
                timings_ms=t_m64,
            )
            self.assertEqual(r_m64["roles"]["imma"]["winner_symbol"], sym_m64)
            self.assertEqual(r_m64["bucket_key"], bk_m64)

            c2 = json.loads(cache_p.read_text(encoding="utf-8"))["entries"]
            self.assertEqual(c2[f"r2b_ada::imma::{tsha}::{sk_m1}"]["winner_symbol"], sym_m1)
            self.assertEqual(c2[f"r2b_ada::imma::{tsha}::{bk_m1}"]["winner_symbol"], sym_m1)
            self.assertEqual(c2[f"r2b_ada::imma::{tsha}::{sk_m64}"]["winner_symbol"], sym_m64)
            self.assertEqual(c2[f"r2b_ada::imma::{tsha}::{bk_m64}"]["winner_symbol"], sym_m64)
            self.assertEqual(c2[f"r2b_ada::imma::{tsha}::{bk_m64}"]["shape_key"], bk_m64)
            self.assertNotIn(wild_key, c2, "multi-regime imma must not emit '*' wildcard on M=64 tune")

    def test_non_gemm_grid_gemv_sizing(self) -> None:
        self.assertEqual(
            _non_gemm_grid(role_op="gemv", p_names_l={"d_out_q", "d_out_scales"}, m_dim=1, n_dim=4096, sk=1, th=128, sm_count=34, is_moe_slot_role=False),
            (32, 1, 1),
        )
        self.assertEqual(
            _non_gemm_grid(role_op="gemv", p_names_l={"d_out_q", "d_out_scales"}, m_dim=1, n_dim=129, sk=1, th=128, sm_count=34, is_moe_slot_role=False),
            (2, 1, 1),
        )
        self.assertEqual(
            _non_gemm_grid(role_op="gemv", p_names_l={"d_out_q", "d_out_scales"}, m_dim=1, n_dim=1, sk=1, th=256, sm_count=34, is_moe_slot_role=False),
            (1, 1, 1),
        )
        self.assertEqual(
            _non_gemm_grid(role_op="gemv", p_names_l={"d_out"}, m_dim=1, n_dim=1024, sk=1, th=128, sm_count=34, is_moe_slot_role=False),
            (256, 1, 1),
        )
        self.assertEqual(
            _non_gemm_grid(role_op="gemv", p_names_l={"d_out"}, m_dim=1, n_dim=10, sk=1, th=128, sm_count=34, is_moe_slot_role=False),
            (3, 1, 1),
        )
        self.assertEqual(
            _non_gemm_grid(role_op="gemv", p_names_l={"d_out"}, m_dim=1, n_dim=5, sk=1, th=32, sm_count=34, is_moe_slot_role=False),
            (5, 1, 1),
        )

    def test_clocks_locked_probe_and_autotune_bundle_fields(self) -> None:
        probe = codegen_autotune._check_gpu_clocks_locked
        with mock.patch("gpu_diag_lib.codegen_autotune.subprocess.run") as mrun:
            mrun.return_value = subprocess.CompletedProcess([], 0, "2535, 2535\n", "")
            self.assertEqual(probe(), (True, None))

            mrun.return_value = subprocess.CompletedProcess([], 0, "1800, 2535\n", "")
            locked, warn = probe()
            self.assertIs(locked, False)
            self.assertTrue(warn and "clocks_unlocked" in warn, f"unexpected warning: {warn}")

            mrun.return_value = subprocess.CompletedProcess(
                [], 0, "2535, [Requested functionality has been deprecated]\n", ""
            )
            locked_d, warn_d = probe()
            self.assertIsNone(locked_d)
            self.assertTrue(warn_d and "clocks_lock_unknown" in warn_d, f"unexpected warning: {warn_d}")

        with tempfile.TemporaryDirectory(prefix="cg_r4_clk_") as td:
            root = Path(td)
            bdir = root / "imma_b"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                op="imma",
                quant="int4_g128",
                variants="regime",
                verify=False,
            )
            r_dry = autotune_bundle(
                bdir,
                rung="r2b_ada",
                m_dim=1,
                n_dim=4096,
                k_dim=4096,
                sm_count=34,
                dry_run=True,
            )
            self.assertIn("clocks_locked", r_dry)
            self.assertIn("warnings", r_dry)
            self.assertIsInstance(r_dry["warnings"], list)

    def test_live_gpu_nan_variant_disqualified_and_all_nonfinite_fails_closed(self) -> None:
        if not shutil.which("nvcc"):
            raise unittest.SkipTest("nvcc required for live GPU sanity test")
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise unittest.SkipTest("live sm_89+ GPU required")
        sm_count = int(dev["sm_count"])

        with tempfile.TemporaryDirectory(prefix="cg_r4_nan_") as td:
            root = Path(td)
            cu_pair = """
#include <cmath>
extern "C" __global__ void k_fast_nan(const float* x, float* d_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        d_out[0] = nanf("");
    } else if (i < n) {
        d_out[i] = x[i];
    }
}
extern "C" __global__ void k_slow_finite(const float* x, float* d_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = x[i];
    #pragma unroll 1
    for (int it = 0; it < 2000; ++it) {
        acc = fmaf(acc, 0.9999f, 0.0001f);
    }
    d_out[i] = acc;
}
"""
            bdir = _make_synthetic_sanity_bundle(
                root, name="nan_pair", cu_src=cu_pair, sym_a="k_fast_nan", sym_b="k_slow_finite"
            )
            res = autotune_bundle(
                bdir,
                rung="r2b_ada",
                rounds=2,
                m_dim=64,
                n_dim=256,
                k_dim=256,
                sm_count=sm_count,
                cache_path=root / "cache_pair.json",
            )
            rr = res["roles"]["sanity_role"]
            self.assertEqual(rr["source"], "mirrored_ab")
            self.assertIs(rr["sanity_checked"], True)
            self.assertIs(rr["l2_flush_enabled"], True)
            self.assertIn("k_fast_nan", rr["non_finite_variants"])
            self.assertNotIn("k_slow_finite", rr["non_finite_variants"])
            self.assertLess(
                rr["median_ms"]["k_fast_nan"],
                rr["median_ms"]["k_slow_finite"],
                f"expected k_fast_nan to be faster than k_slow_finite: {rr['median_ms']}",
            )
            self.assertEqual(rr["winner_symbol"], "k_slow_finite")
            self.assertIn("clocks_locked", res)
            self.assertIn("warnings", res)

            # Tail isolation: k_nan_all writes NaN beyond k_good_half's range; k_good_half must NOT inherit stale NaN.
            cu_tail = """
#include <cmath>
extern "C" __global__ void k_nan_all(const float* x, float* d_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d_out[i] = (i == n - 1) ? nanf("") : x[i];
}
extern "C" __global__ void k_good_half(const float* x, float* d_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 2) return;
    float acc = x[i];
    #pragma unroll 1
    for (int it = 0; it < 500; ++it) {
        acc = fmaf(acc, 0.999f, 0.001f);
    }
    d_out[i] = acc;
}
"""
            bdir_tail = _make_synthetic_sanity_bundle(
                root, name="nan_tail", cu_src=cu_tail, sym_a="k_nan_all", sym_b="k_good_half"
            )
            res_tail = autotune_bundle(
                bdir_tail,
                rung="r2b_ada",
                rounds=2,
                m_dim=64,
                n_dim=256,
                k_dim=256,
                sm_count=sm_count,
                cache_path=root / "cache_tail.json",
            )
            rr_tail = res_tail["roles"]["sanity_role"]
            self.assertIs(rr_tail["sanity_checked"], True)
            self.assertIn("k_nan_all", rr_tail["non_finite_variants"])
            self.assertNotIn("k_good_half", rr_tail["non_finite_variants"])
            self.assertEqual(rr_tail["winner_symbol"], "k_good_half")

            # Fail-closed when ALL variants produce NaN/Inf.
            cu_all_bad = """
#include <cmath>
extern "C" __global__ void k_bad_nan(const float* x, float* d_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && n > 0) d_out[0] = nanf("");
    else if (i < n) d_out[i] = x[i];
}
extern "C" __global__ void k_bad_inf(const float* x, float* d_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && n > 0) d_out[0] = INFINITY;
    else if (i < n) d_out[i] = x[i];
}
"""
            bdir_bad = _make_synthetic_sanity_bundle(
                root, name="all_bad", cu_src=cu_all_bad, sym_a="k_bad_nan", sym_b="k_bad_inf"
            )
            with self.assertRaises(ValueError) as ctx:
                autotune_bundle(
                    bdir_bad,
                    rung="r2b_ada",
                    rounds=2,
                    m_dim=64,
                    n_dim=256,
                    k_dim=256,
                    sm_count=sm_count,
                    cache_path=root / "cache_bad.json",
                )
            self.assertIn("AUTOTUNE_ALL_VARIANTS_NON_FINITE", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
