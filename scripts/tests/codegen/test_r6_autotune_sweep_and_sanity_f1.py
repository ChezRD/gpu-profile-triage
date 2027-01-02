"""Round-6 F1.3 tests: safe wildcard policy, --regime-sweep 5-bucket cubin-reusing sweep, parallel cubin compile, and 6-role/kind=3 sanity."""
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

from gpu_diag_lib import cli_parser, codegen_autotune  # noqa: E402
from gpu_diag_lib.codegen_autotune import (  # noqa: E402
    _sanity_buf_kind,
    autotune_bundle,
    bucket_shape_key,
)
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import compute_table_sha256  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402


def _make_synthetic_bundle(
    root: Path,
    *,
    name: str,
    role_name: str,
    role_op: str,
    cu_files: dict[str, str],
    variants: list[dict],
    c_abi_params: list[dict],
) -> Path:
    bdir = root / name
    common_dir = bdir / "common"
    kern_dir = bdir / "r2b_ada"
    common_dir.mkdir(parents=True, exist_ok=True)
    kern_dir.mkdir(parents=True, exist_ok=True)
    api_h = common_dir / "cg_bundle_api.h"
    api_h.write_text("#pragma once\n", encoding="utf-8")
    api_sha = hashlib.sha256(api_h.read_bytes()).hexdigest()
    for rel_p, src in cu_files.items():
        fp = bdir / rel_p
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(src, encoding="utf-8")
    manifest = {
        "common": {"bundle_api_sha256": api_sha},
        "emitted_rungs": ["r2b_ada"],
        "default_rung": "r2b_ada",
        "roles_spec": {
            role_name: {
                "op": role_op,
                "c_abi_params": c_abi_params,
            }
        },
        "rungs": {
            "r2b_ada": {
                "anchor_sm": "sm_89",
                "role_tables": {
                    role_name: {
                        "variants": variants,
                        "table_sha256": compute_table_sha256(variants),
                    }
                },
            }
        },
    }
    (bdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bdir


def _make_pair_variants(rel_p: str, sym_a: str, sym_b: str) -> list[dict]:
    return [
        {
            "symbol": sym_a,
            "path": rel_p,
            "tile": {"bm": 0, "bn": 0, "bk": 0, "stages": 0, "split_k": 1},
            "launch": {
                "threads_per_cta": 128,
                "min_blocks_per_sm": 1,
                "max_regs": 0,
                "static_smem_bytes": 0,
                "dyn_smem_bytes": 0,
            },
            "regime_bounds": {"min_m": 1, "max_m": 0},
        },
        {
            "symbol": sym_b,
            "path": rel_p,
            "tile": {"bm": 0, "bn": 0, "bk": 0, "stages": 0, "split_k": 1},
            "launch": {
                "threads_per_cta": 256,
                "min_blocks_per_sm": 1,
                "max_regs": 0,
                "static_smem_bytes": 0,
                "dyn_smem_bytes": 0,
            },
            "regime_bounds": {"min_m": 1, "max_m": 0},
        },
    ]


class AutotuneSweepAndSanityF1Tests(unittest.TestCase):
    @staticmethod
    def _require_live_sm89() -> int:
        if not shutil.which("nvcc"):
            raise unittest.SkipTest("nvcc required for live GPU autotune tests")
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise unittest.SkipTest("live sm_89+ GPU required")
        return int(dev["sm_count"])

    def test_01_safe_wildcard_policy_multi_regime_vs_uniform(self) -> None:
        """Multi-regime roles omit '*' wildcard; uniform roles retain '*' wildcard."""
        with tempfile.TemporaryDirectory(prefix="cg_r6_wild_") as td:
            root = Path(td)
            b_imma = root / "imma_b"
            c_imma = root / "imma_cache.json"
            emit_multirung_bundle(
                out_dir=b_imma,
                rungs="r2b_ada",
                op="imma",
                quant="int4_g128",
                variants="regime",
                verify=False,
            )
            man_i = json.loads((b_imma / "bundle_manifest.json").read_text(encoding="utf-8"))
            rt_i = man_i["rungs"]["r2b_ada"]["role_tables"]["imma"]
            tsha_i = str(rt_i["table_sha256"])
            syms_i = [str(v["symbol"]) for v in rt_i["variants"]]
            fake_i = {s: [4.0 + idx, 4.1 + idx] for idx, s in enumerate(syms_i)}
            fake_i[syms_i[0]] = [0.5, 0.55]
            autotune_bundle(
                b_imma,
                rung="r2b_ada",
                m_dim=128,
                n_dim=4096,
                k_dim=4096,
                sm_count=34,
                cache_path=c_imma,
                timings_ms=fake_i,
            )
            e_imma = json.loads(c_imma.read_text(encoding="utf-8"))["entries"]
            self.assertIn(f"r2b_ada::imma::{tsha_i}::M128_N4096_K4096_SM34", e_imma)
            self.assertIn(f"r2b_ada::imma::{tsha_i}::B_M65_256_SM34", e_imma)
            self.assertNotIn(
                f"r2b_ada::imma::{tsha_i}::*",
                e_imma,
                "Multi-regime imma role must NOT emit '*' wildcard from single-shape tune",
            )

            b_dense = root / "dense_b"
            c_dense = root / "dense_cache.json"
            emit_multirung_bundle(
                out_dir=b_dense,
                rungs="r2b_ada",
                profile="llm_dense",
                variants="regime",
                verify=False,
            )
            res_d = autotune_bundle(
                b_dense,
                rung="r2b_ada",
                m_dim=128,
                n_dim=1024,
                k_dim=1024,
                sm_count=34,
                cache_path=c_dense,
                timings_ms={"_stub": [1.0]},
            )
            e_dense = json.loads(c_dense.read_text(encoding="utf-8"))["entries"]
            for multi_role in ("proj", "proj_s4", "proj_s8_tiled", "proj_splitk"):
                tsha = res_d["roles"][multi_role]["table_sha256"]
                self.assertIn(f"r2b_ada::{multi_role}::{tsha}::B_M65_256_SM34", e_dense)
                self.assertNotIn(
                    f"r2b_ada::{multi_role}::{tsha}::*",
                    e_dense,
                    f"Multi-regime role {multi_role} must NOT write '*' wildcard",
                )
            for uni_role in ("attn_decode", "proj_decode", "norm_qk_rope_kv", "gpu_sample"):
                tsha = res_d["roles"][uni_role]["table_sha256"]
                self.assertIn(
                    f"r2b_ada::{uni_role}::{tsha}::*",
                    e_dense,
                    f"Uniform role {uni_role} should retain '*' wildcard",
                )

    def test_02_cli_regime_sweep_and_live_5_bucket_coverage(self) -> None:
        """CLI parses --regime-sweep; live sweep populates all 5 buckets for proj without redundant nvcc compiles."""
        ap = cli_parser.build_arg_parser()
        ns_def = ap.parse_args(["bundle-autotune", "/tmp/dummy_bundle"])
        self.assertIs(ns_def.regime_sweep, False)
        ns_on = ap.parse_args(["bundle-autotune", "/tmp/dummy_bundle", "--regime-sweep"])
        self.assertIs(ns_on.regime_sweep, True)

        sm_count = self._require_live_sm89()
        with tempfile.TemporaryDirectory(prefix="cg_r6_sweep_") as td:
            root = Path(td)
            bdir = root / "dense_sweep"
            cache_p = root / "autotune_cache.json"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="llm_dense",
                variants="regime",
                verify=False,
            )
            res = autotune_bundle(
                bdir,
                rung="r2b_ada",
                rounds=2,
                n_dim=1024,
                k_dim=1024,
                sm_count=sm_count,
                cache_path=cache_p,
                regime_sweep=True,
            )
            self.assertTrue(res["passed"])
            self.assertIs(res["regime_sweep"], True)
            self.assertEqual(res["swept_m_values"], [1, 16, 64, 128, 512])
            expected_buckets = [bucket_shape_key(m, sm_count) for m in (1, 16, 64, 128, 512)]
            self.assertEqual(res["swept_buckets"], expected_buckets)
            # Each role's .cu file must be compiled at most once across all 5 M shapes.
            self.assertLessEqual(int(res["cubin_compiles"]), int(res["role_count"]))

            entries = json.loads(cache_p.read_text(encoding="utf-8"))["entries"]
            for multi_role in ("proj", "proj_s4", "proj_s8_tiled", "proj_splitk"):
                tsha = res["roles"][multi_role]["table_sha256"]
                self.assertNotIn(f"r2b_ada::{multi_role}::{tsha}::*", entries)
                for m_val, bk in zip((1, 16, 64, 128, 512), expected_buckets, strict=True):
                    bk_key = f"r2b_ada::{multi_role}::{tsha}::{bk}"
                    ex_key = f"r2b_ada::{multi_role}::{tsha}::M{m_val}_N1024_K1024_SM{sm_count}"
                    self.assertIn(bk_key, entries, f"Missing bucket {bk_key}")
                    self.assertIn(ex_key, entries, f"Missing exact key {ex_key}")
                    self.assertEqual(entries[bk_key]["shape_key"], bk)
                    self.assertEqual(entries[bk_key]["source"], "mirrored_ab")
                    self.assertIs(entries[bk_key]["sanity_checked"], True)

    def test_03_parallel_cubin_compile_caps_by_cpu_budget(self) -> None:
        """Distinct variant .cu files compile via ThreadPoolExecutor capped by resolve_dynamic_cpu_budget."""
        cu_files = {
            f"r2b_ada/v{i}.cu": f'extern "C" __global__ void k_v{i}(const float* x, float* d_out, int n) {{ (void)x; (void)d_out; (void)n; }}\n'
            for i in range(3)
        }
        variants = [
            {
                "symbol": f"k_v{i}",
                "path": f"r2b_ada/v{i}.cu",
                "tile": {"bm": 0, "bn": 0, "bk": 0, "stages": 0, "split_k": 1},
                "launch": {"threads_per_cta": 128, "min_blocks_per_sm": 1, "max_regs": 0, "static_smem_bytes": 0, "dyn_smem_bytes": 0},
                "regime_bounds": {"min_m": 1, "max_m": 0},
            }
            for i in range(3)
        ]
        params = [
            {"name": "x", "c_type": "const float*", "kind": "dev_ptr"},
            {"name": "d_out", "c_type": "float*", "kind": "dev_ptr"},
            {"name": "n", "c_type": "int", "kind": "scalar"},
        ]
        with tempfile.TemporaryDirectory(prefix="cg_r6_par_") as td:
            root = Path(td)
            bdir = _make_synthetic_bundle(
                root,
                name="par3",
                role_name="par_role",
                role_op="custom_par",
                cu_files=cu_files,
                variants=variants,
                c_abi_params=params,
            )
            recorded_max_workers: list[int | None] = []
            real_tpe = codegen_autotune.ThreadPoolExecutor

            class _SpyExecutor(real_tpe):
                def __init__(self, max_workers=None, *args, **kwargs):
                    recorded_max_workers.append(max_workers)
                    super().__init__(max_workers, *args, **kwargs)

            def _fake_run(cmd, *args, **kwargs):
                if "-cubin" in cmd:
                    out_p = Path(cmd[cmd.index("-o") + 1])
                    out_p.write_bytes(b"cubin")
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                if "-lcuda" in cmd:
                    out_p = Path(cmd[cmd.index("-o") + 1])
                    out_p.write_bytes(b"exe")
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                payload = {
                    "l2_flush_enabled": True,
                    "l2_flush_bytes": 33554432,
                    "timed_two_stage": False,
                    "sanity_checked": True,
                    "checked_buf_count": 1,
                    "non_finite_variants": [],
                    "timings_ms": {f"k_v{i}": [1.0 + i, 1.1 + i] for i in range(3)},
                }
                return subprocess.CompletedProcess(cmd, 0, json.dumps(payload) + "\n", "")

            cubin_cache: dict[str, Path] = {}
            compile_stats = {"compiled": 0, "reused": 0}
            with (
                mock.patch("gpu_diag_lib.codegen_autotune.shutil.which", return_value="/usr/bin/nvcc"),
                mock.patch("gpu_diag_lib.codegen_autotune.probe_live_cuda_device", return_value={"sm_num": 89, "sm_count": 34, "vram_bytes": 16 * 1024**3}),
                mock.patch("gpu_diag_lib.codegen_autotune.resolve_dynamic_cpu_budget", return_value=2),
                mock.patch("gpu_diag_lib.codegen_autotune.ThreadPoolExecutor", _SpyExecutor),
                mock.patch("gpu_diag_lib.codegen_autotune.subprocess.run", side_effect=_fake_run),
            ):
                t_res, err = codegen_autotune._measure_role_variants_gpu(
                    bdir,
                    anchor_sm="sm_89",
                    target_sm_num=89,
                    variants=variants,
                    c_abi_params=params,
                    schedule=[["k_v0", "k_v1", "k_v2"]],
                    m_dim=64,
                    n_dim=256,
                    k_dim=256,
                    sm_count=34,
                    cubin_cache=cubin_cache,
                    cubin_dir=root / "ccache",
                    compile_stats=compile_stats,
                )
            self.assertIsNone(err)
            self.assertIsNotNone(t_res)
            self.assertEqual(recorded_max_workers, [2])
            self.assertEqual(compile_stats["compiled"], 3)
            self.assertEqual(compile_stats["reused"], 0)

    def test_04_six_role_sanity_classification_and_live_gpu(self) -> None:
        """All 6 previously unsanitized roles classify mutable outputs and pass live RTX 4060 Ti sanity checks."""
        # Exact classification unit checks (positive + read-only negative).
        self.assertEqual(_sanity_buf_kind("kv_pages", "uint32_t*"), 2)
        self.assertEqual(_sanity_buf_kind("k_b1", "uint32_t*"), 2)
        self.assertEqual(_sanity_buf_kind("out_token_ids", "int32_t*"), 3)
        self.assertEqual(_sanity_buf_kind("out_page_ids", "int32_t*"), 3)
        self.assertEqual(_sanity_buf_kind("out_n_selected", "int32_t*"), 3)
        self.assertEqual(_sanity_buf_kind("y_fp4_u32", "uint32_t*"), 2)
        self.assertEqual(_sanity_buf_kind("y_scales_ue4m3", "uint32_t*"), 2)
        self.assertEqual(_sanity_buf_kind("c_i32", "int32_t*"), 2)
        self.assertEqual(_sanity_buf_kind("w_q24", "int32_t*"), 2)
        self.assertEqual(_sanity_buf_kind("w_q7_24", "int32_t*"), 2)
        self.assertIsNone(_sanity_buf_kind("k_b1", "const uint32_t*"))
        self.assertIsNone(_sanity_buf_kind("token_ids", "const int32_t*"))

        sm_count = self._require_live_sm89()
        with tempfile.TemporaryDirectory(prefix="cg_r6_six_") as td:
            root = Path(td)
            # Check norm_quant_fp4 manifest ABI on r5_bw_rtx (host sm_89 cannot run sm_120a cubins directly).
            b_fp4 = root / "fp4_r5"
            emit_multirung_bundle(
                out_dir=b_fp4,
                rungs="r5_bw_rtx",
                profile="llm_dense",
                model_traits="weight_quant=nvfp4",
                variants="regime",
                verify=False,
            )
            man_fp4 = json.loads((b_fp4 / "bundle_manifest.json").read_text(encoding="utf-8"))
            fp4_params = man_fp4["roles_spec"]["norm_quant_fp4"]["c_abi_params"]
            fp4_checked = [p["name"] for p in fp4_params if _sanity_buf_kind(p["name"], p["c_type"]) is not None]
            self.assertIn("y_fp4_u32", fp4_checked)
            self.assertIn("y_scales_ue4m3", fp4_checked)

            # Live sm_89 check for norm_quant_fp4 ABI output buffers.
            fp4_cu = """
#include <cstdint>
extern "C" __global__ void k_fp4_a(const uint32_t* x_q_in, uint32_t* y_fp4_u32, uint32_t* y_scales_ue4m3, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y_fp4_u32[i] = x_q_in[i] | 1u; y_scales_ue4m3[i] = 0x38383838u; }
}
extern "C" __global__ void k_fp4_b(const uint32_t* x_q_in, uint32_t* y_fp4_u32, uint32_t* y_scales_ue4m3, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y_fp4_u32[i] = x_q_in[i] ^ 0x55555555u; y_scales_ue4m3[i] = 0x3C3C3C3Cu; }
}
"""
            b_fp4_live = _make_synthetic_bundle(
                root,
                name="fp4_live",
                role_name="norm_quant_fp4",
                role_op="norm_quant",
                cu_files={"r2b_ada/fp4_pair.cu": fp4_cu},
                variants=_make_pair_variants("r2b_ada/fp4_pair.cu", "k_fp4_a", "k_fp4_b"),
                c_abi_params=[
                    {"name": "x_q_in", "c_type": "const uint32_t*", "kind": "dev_ptr"},
                    {"name": "y_fp4_u32", "c_type": "uint32_t*", "kind": "dev_ptr"},
                    {"name": "y_scales_ue4m3", "c_type": "uint32_t*", "kind": "dev_ptr"},
                    {"name": "n", "c_type": "int", "kind": "scalar"},
                ],
            )
            r_fp4 = autotune_bundle(b_fp4_live, rung="r2b_ada", m_dim=64, n_dim=256, k_dim=256, sm_count=sm_count, cache_path=root / "c_fp4.json")
            self.assertIs(r_fp4["roles"]["norm_quant_fp4"]["sanity_checked"], True)
            self.assertEqual(r_fp4["roles"]["norm_quant_fp4"]["checked_buf_count"], 2)
            self.assertEqual(r_fp4["roles"]["norm_quant_fp4"]["non_finite_variants"], [])

            for prof, target_roles in (
                ("llm_dense", ("norm_qk_rope_kv", "gpu_sample")),
                ("llm_speculative", ("retrieve_2stage",)),
                ("train_full", ("train_crt_gemm", "train_opt_q7_24")),
            ):
                bdir = root / f"prof_{prof}"
                emit_multirung_bundle(
                    out_dir=bdir,
                    rungs="r2b_ada",
                    profile=prof,
                    variants="regime",
                    verify=False,
                )
                res = autotune_bundle(
                    bdir,
                    rung="r2b_ada",
                    rounds=2,
                    m_dim=64,
                    n_dim=1024,
                    k_dim=1024,
                    sm_count=sm_count,
                    cache_path=root / f"c_{prof}.json",
                )
                for role in target_roles:
                    rr = res["roles"][role]
                    self.assertEqual(rr["source"], "mirrored_ab", f"{prof}/{role} fell back: {rr}")
                    self.assertIs(rr["sanity_checked"], True, f"{prof}/{role} sanity_checked != True: {rr}")
                    self.assertGreaterEqual(int(rr["checked_buf_count"]), 1, f"{prof}/{role} checked_buf_count < 1: {rr}")
                    self.assertEqual(rr["non_finite_variants"], [], f"{prof}/{role} unexpected non_finite: {rr}")

    def test_05_live_kind3_sentinel_accepts_zero_and_flags_noop(self) -> None:
        """kind=3 0xDEADBEEFu sentinel accepts valid 0 token/page IDs and disqualifies/fails-closed on no-op kernels."""
        sm_count = self._require_live_sm89()
        params = [
            {"name": "x_in", "c_type": "const int32_t*", "kind": "dev_ptr"},
            {"name": "out_token_ids", "c_type": "int32_t*", "kind": "dev_ptr"},
            {"name": "out_page_ids", "c_type": "int32_t*", "kind": "dev_ptr"},
            {"name": "out_n_selected", "c_type": "int32_t*", "kind": "dev_ptr"},
            {"name": "n", "c_type": "int", "kind": "scalar"},
        ]
        cu_mixed = """
#include <cstdint>
extern "C" __global__ void k_noop_sentinel(
    const int32_t* x_in, int32_t* out_token_ids, int32_t* out_page_ids, int32_t* out_n_selected, int n
) {
    (void)x_in; (void)out_token_ids; (void)out_page_ids; (void)out_n_selected; (void)n;
}
extern "C" __global__ void k_slow_valid_zero(
    const int32_t* x_in, int32_t* out_token_ids, int32_t* out_page_ids, int32_t* out_n_selected, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i != 0 || n <= 0) return;
    int32_t acc = x_in[0];
    #pragma unroll 1
    for (int it = 0; it < 2000; ++it) acc = acc * 1664525 + 1013904223;
    (void)acc;
    out_token_ids[0] = 0;
    out_page_ids[0] = 0;
    out_n_selected[0] = 0;
}
"""
        cu_all_noop = """
#include <cstdint>
extern "C" __global__ void k_noop_a(
    const int32_t* x_in, int32_t* out_token_ids, int32_t* out_page_ids, int32_t* out_n_selected, int n
) { (void)x_in; (void)out_token_ids; (void)out_page_ids; (void)out_n_selected; (void)n; }
extern "C" __global__ void k_noop_b(
    const int32_t* x_in, int32_t* out_token_ids, int32_t* out_page_ids, int32_t* out_n_selected, int n
) { (void)x_in; (void)out_token_ids; (void)out_page_ids; (void)out_n_selected; (void)n; }
"""
        with tempfile.TemporaryDirectory(prefix="cg_r6_k3_") as td:
            root = Path(td)
            b_mixed = _make_synthetic_bundle(
                root,
                name="k3_mixed",
                role_name="k3_role",
                role_op="sample",
                cu_files={"r2b_ada/k3_mixed.cu": cu_mixed},
                variants=_make_pair_variants("r2b_ada/k3_mixed.cu", "k_noop_sentinel", "k_slow_valid_zero"),
                c_abi_params=params,
            )
            res = autotune_bundle(
                b_mixed,
                rung="r2b_ada",
                rounds=2,
                m_dim=64,
                n_dim=256,
                k_dim=256,
                sm_count=sm_count,
                cache_path=root / "c_mixed.json",
            )
            rr = res["roles"]["k3_role"]
            self.assertEqual(rr["source"], "mirrored_ab")
            self.assertIs(rr["sanity_checked"], True)
            self.assertEqual(rr["checked_buf_count"], 3)
            self.assertIn("k_noop_sentinel", rr["non_finite_variants"])
            self.assertNotIn("k_slow_valid_zero", rr["non_finite_variants"])
            self.assertLess(rr["median_ms"]["k_noop_sentinel"], rr["median_ms"]["k_slow_valid_zero"])
            self.assertEqual(rr["winner_symbol"], "k_slow_valid_zero")

            b_bad = _make_synthetic_bundle(
                root,
                name="k3_all_noop",
                role_name="k3_role",
                role_op="sample",
                cu_files={"r2b_ada/k3_bad.cu": cu_all_noop},
                variants=_make_pair_variants("r2b_ada/k3_bad.cu", "k_noop_a", "k_noop_b"),
                c_abi_params=params,
            )
            with self.assertRaises(ValueError) as ctx:
                autotune_bundle(
                    b_bad,
                    rung="r2b_ada",
                    rounds=2,
                    m_dim=64,
                    n_dim=256,
                    k_dim=256,
                    sm_count=sm_count,
                    cache_path=root / "c_bad.json",
                )
            self.assertIn("AUTOTUNE_ALL_VARIANTS_NON_FINITE", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
