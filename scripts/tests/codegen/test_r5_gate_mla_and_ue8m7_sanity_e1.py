"""Round-5 E1.3 tests: attn=mla kv_producer gate exemption and honest typed UE8M7/quantized autotune sanity."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_autotune import autotune_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import compute_table_sha256  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402


def _make_synthetic_bundle(
    root: Path,
    *,
    name: str,
    cu_src: str,
    sym_a: str,
    sym_b: str,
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
    cu_rel = "r2b_ada/e13_pair.cu"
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
            "e13_role": {
                "op": "custom_e13",
                "c_abi_params": c_abi_params,
            }
        },
        "rungs": {
            "r2b_ada": {
                "anchor_sm": "sm_89",
                "role_tables": {
                    "e13_role": {
                        "variants": variants,
                        "table_sha256": compute_table_sha256(variants),
                    }
                },
            }
        },
    }
    (bdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bdir


def _write_mutated_bundle(base_dir: Path, tmp_root: Path, name: str, manifest: dict) -> Path:
    mdir = tmp_root / name
    mdir.mkdir(parents=True, exist_ok=True)
    for child in base_dir.iterdir():
        if child.name == "bundle_manifest.json":
            continue
        dst = mdir / child.name
        if not dst.exists():
            dst.symlink_to(child)
    (mdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mdir


_I8_UE8M7_PARAMS = [
    {"name": "x_q", "c_type": "const uint32_t*", "kind": "dev_ptr"},
    {"name": "d_out_q", "c_type": "uint32_t*", "kind": "dev_ptr"},
    {"name": "d_out_scales", "c_type": "uint16_t*", "kind": "dev_ptr"},
    {"name": "n", "c_type": "int", "kind": "scalar"},
]

_CTRL_ONLY_PARAMS = [
    {"name": "x_in", "c_type": "const int32_t*", "kind": "dev_ptr"},
    {"name": "d_ring_out", "c_type": "uint32_t*", "kind": "dev_ptr"},
    {"name": "n", "c_type": "int", "kind": "scalar"},
]


class GateMlaAndUe8m7SanityE1Tests(unittest.TestCase):
    @staticmethod
    def _require_live_sm89() -> int:
        if not shutil.which("nvcc"):
            raise unittest.SkipTest("nvcc required for live GPU sanity tests")
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise unittest.SkipTest("live sm_89+ GPU required")
        return int(dev["sm_count"])

    def test_01_mla_profile_gate_exempts_kv_producer_but_non_mla_fails(self) -> None:
        """llm_dense+attn=mla passes verify_bundle without kv_producer; non-MLA without kv_producer still fails."""
        with tempfile.TemporaryDirectory(prefix="cg_r5_mla_") as td:
            root = Path(td)
            b_mla = root / "dense_mla"
            emit_multirung_bundle(
                out_dir=b_mla,
                rungs="all",
                profile="llm_dense",
                fusion_level="L1",
                model_traits="attn=mla",
                variants="regime",
                verify=False,
            )
            res_mla = verify_bundle(b_mla, strict=False, profile="llm_dense")
            self.assertTrue(res_mla["passed"], f"llm_dense+attn=mla failed verify_bundle: {res_mla['failures']}")

            b_std = root / "dense_std"
            emit_multirung_bundle(
                out_dir=b_std,
                rungs="r2b_ada",
                profile="llm_dense",
                fusion_level="L1",
                variants="regime",
                verify=False,
            )
            res_std = verify_bundle(b_std, strict=False, profile="llm_dense")
            self.assertTrue(res_std["passed"], f"non-MLA baseline failed: {res_std['failures']}")

            man_std = json.loads((b_std / "bundle_manifest.json").read_text(encoding="utf-8"))
            mut_man = copy.deepcopy(man_std)
            self.assertIn("norm_qk_rope_kv", mut_man["roles_spec"])
            del mut_man["roles_spec"]["norm_qk_rope_kv"]
            for rm in mut_man["rungs"].values():
                rm.get("role_tables", {}).pop("norm_qk_rope_kv", None)
            mut_dir = _write_mutated_bundle(b_std, root, "dense_std_no_kv", mut_man)
            res_mut = verify_bundle(mut_dir, strict=False, profile="llm_dense")
            self.assertFalse(res_mut["passed"], "non-MLA llm_dense without kv_producer must fail")
            self.assertTrue(
                any("BUNDLE_PROFILE_MISSING_CAPABILITY" in f and "kv_producer" in f for f in res_mut["failures"]),
                f"Expected BUNDLE_PROFILE_MISSING_CAPABILITY for kv_producer, got: {res_mut['failures']}",
            )

    def test_02_live_llm_dense_l2_hot_roles_have_real_sanity_checks(self) -> None:
        """All 7 hot i8_ue8m7 llm_dense L2 roles execute real sanity checks with checked_buf_count >= 1."""
        sm_count = self._require_live_sm89()
        hot_roles = (
            "proj",
            "proj_decode",
            "proj_s4",
            "attn_prefill",
            "l2_gate_up_act",
            "norm_qk_rope_q",
            "embed_lookup",
        )
        with tempfile.TemporaryDirectory(prefix="cg_r5_l2_sanity_") as td:
            root = Path(td)
            bdir = root / "llm_l2"
            cache_p = root / "autotune_cache.json"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="llm_dense",
                fusion_level="L2",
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
                cache_path=cache_p,
            )
            self.assertTrue(res["passed"])
            cache_entries = json.loads(cache_p.read_text(encoding="utf-8"))["entries"]
            shape_key = res["shape_key"]
            for role in hot_roles:
                rr = res["roles"][role]
                self.assertEqual(rr["source"], "mirrored_ab", f"{role} fell back: {rr}")
                self.assertIs(rr["sanity_checked"], True, f"{role} sanity_checked != True: {rr}")
                self.assertGreaterEqual(int(rr["checked_buf_count"]), 1, f"{role} checked_buf_count < 1: {rr}")
                tsha = rr["table_sha256"]
                exact_k = f"r2b_ada::{role}::{tsha}::{shape_key}"
                self.assertIn(exact_k, cache_entries)
                self.assertIs(cache_entries[exact_k]["sanity_checked"], True)
                self.assertGreaterEqual(int(cache_entries[exact_k]["checked_buf_count"]), 1)

    def test_03_live_ue8m7_nan_inf_scale_disqualified(self) -> None:
        """Synthetic i8_ue8m7 kernel writing 0x7F80 UE8M7 Inf/NaN scale is disqualified despite being faster."""
        sm_count = self._require_live_sm89()
        cu_src = """
#include <cstdint>
extern "C" __global__ void k_fast_ue8m7_bad(
    const uint32_t* x_q, uint32_t* d_out_q, uint16_t* d_out_scales, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d_out_q[i] = x_q[i] ^ 0x11111111u;
        d_out_scales[i] = (i == 0) ? (uint16_t)0x7F80u : (uint16_t)0x3C00u;
    }
}
extern "C" __global__ void k_slow_ue8m7_ok(
    const uint32_t* x_q, uint32_t* d_out_q, uint16_t* d_out_scales, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t acc = x_q[i];
    #pragma unroll 1
    for (int it = 0; it < 2000; ++it) {
        acc = acc * 1664525u + 1013904223u;
    }
    d_out_q[i] = acc | 1u;
    d_out_scales[i] = (uint16_t)(0x3C00u | (acc & 0x003Fu));
}
"""
        with tempfile.TemporaryDirectory(prefix="cg_r5_ue8m7_bad_") as td:
            root = Path(td)
            bdir = _make_synthetic_bundle(
                root,
                name="ue8m7_bad",
                cu_src=cu_src,
                sym_a="k_fast_ue8m7_bad",
                sym_b="k_slow_ue8m7_ok",
                c_abi_params=_I8_UE8M7_PARAMS,
            )
            res = autotune_bundle(
                bdir,
                rung="r2b_ada",
                rounds=2,
                m_dim=64,
                n_dim=256,
                k_dim=256,
                sm_count=sm_count,
                cache_path=root / "cache.json",
            )
            rr = res["roles"]["e13_role"]
            self.assertEqual(rr["source"], "mirrored_ab")
            self.assertIs(rr["sanity_checked"], True)
            self.assertEqual(rr["checked_buf_count"], 2)
            self.assertIn("k_fast_ue8m7_bad", rr["non_finite_variants"])
            self.assertNotIn("k_slow_ue8m7_ok", rr["non_finite_variants"])
            self.assertLess(rr["median_ms"]["k_fast_ue8m7_bad"], rr["median_ms"]["k_slow_ue8m7_ok"])
            self.assertEqual(rr["winner_symbol"], "k_slow_ue8m7_ok")

    def test_04_live_noop_all_zero_i8_ue8m7_disqualified(self) -> None:
        """No-op and partial-zero i8_ue8m7 kernels are disqualified; clean non-zero variant wins."""
        sm_count = self._require_live_sm89()
        cases = (
            (
                "noop_both",
                "k_fast_noop",
                """
#include <cstdint>
extern "C" __global__ void k_fast_noop(
    const uint32_t* x_q, uint32_t* d_out_q, uint16_t* d_out_scales, int n
) {
    (void)x_q; (void)d_out_q; (void)d_out_scales; (void)n;
}
extern "C" __global__ void k_slow_valid(
    const uint32_t* x_q, uint32_t* d_out_q, uint16_t* d_out_scales, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t acc = x_q[i];
    #pragma unroll 1
    for (int it = 0; it < 2000; ++it) {
        acc = acc * 1664525u + 1013904223u;
    }
    d_out_q[i] = acc | 1u;
    d_out_scales[i] = (uint16_t)0x3C00u;
}
""",
            ),
            (
                "zero_scales_only",
                "k_fast_zero_scales",
                """
#include <cstdint>
extern "C" __global__ void k_fast_zero_scales(
    const uint32_t* x_q, uint32_t* d_out_q, uint16_t* d_out_scales, int n
) {
    (void)d_out_scales;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d_out_q[i] = x_q[i] | 1u;
}
extern "C" __global__ void k_slow_valid(
    const uint32_t* x_q, uint32_t* d_out_q, uint16_t* d_out_scales, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t acc = x_q[i];
    #pragma unroll 1
    for (int it = 0; it < 2000; ++it) {
        acc = acc * 1664525u + 1013904223u;
    }
    d_out_q[i] = acc | 1u;
    d_out_scales[i] = (uint16_t)0x3C00u;
}
""",
            ),
            (
                "zero_data_only",
                "k_fast_zero_data",
                """
#include <cstdint>
extern "C" __global__ void k_fast_zero_data(
    const uint32_t* x_q, uint32_t* d_out_q, uint16_t* d_out_scales, int n
) {
    (void)x_q; (void)d_out_q;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d_out_scales[i] = (uint16_t)0x3C00u;
}
extern "C" __global__ void k_slow_valid(
    const uint32_t* x_q, uint32_t* d_out_q, uint16_t* d_out_scales, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t acc = x_q[i];
    #pragma unroll 1
    for (int it = 0; it < 2000; ++it) {
        acc = acc * 1664525u + 1013904223u;
    }
    d_out_q[i] = acc | 1u;
    d_out_scales[i] = (uint16_t)0x3C00u;
}
""",
            ),
        )
        with tempfile.TemporaryDirectory(prefix="cg_r5_noop_") as td:
            root = Path(td)
            for cname, bad_sym, cu_src in cases:
                with self.subTest(case=cname):
                    bdir = _make_synthetic_bundle(
                        root,
                        name=cname,
                        cu_src=cu_src,
                        sym_a=bad_sym,
                        sym_b="k_slow_valid",
                        c_abi_params=_I8_UE8M7_PARAMS,
                    )
                    res = autotune_bundle(
                        bdir,
                        rung="r2b_ada",
                        rounds=2,
                        m_dim=64,
                        n_dim=256,
                        k_dim=256,
                        sm_count=sm_count,
                        cache_path=root / f"cache_{cname}.json",
                    )
                    rr = res["roles"]["e13_role"]
                    self.assertEqual(rr["source"], "mirrored_ab")
                    self.assertIs(rr["sanity_checked"], True)
                    self.assertEqual(rr["checked_buf_count"], 2)
                    self.assertIn(bad_sym, rr["non_finite_variants"])
                    self.assertNotIn("k_slow_valid", rr["non_finite_variants"])
                    self.assertLess(rr["median_ms"][bad_sym], rr["median_ms"]["k_slow_valid"])
                    self.assertEqual(rr["winner_symbol"], "k_slow_valid")

    def test_05_live_zero_check_buf_role_reports_honest_false(self) -> None:
        """Role with zero checkable output buffers reports sanity_checked=False and checked_buf_count=0."""
        sm_count = self._require_live_sm89()
        cu_src = """
#include <cstdint>
extern "C" __global__ void k_ctrl_a(const int32_t* x_in, uint32_t* d_ring_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d_ring_out[i] = (uint32_t)x_in[i];
}
extern "C" __global__ void k_ctrl_b(const int32_t* x_in, uint32_t* d_ring_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d_ring_out[i] = (uint32_t)(x_in[i] + 1);
}
"""
        with tempfile.TemporaryDirectory(prefix="cg_r5_zero_cb_") as td:
            root = Path(td)
            bdir = _make_synthetic_bundle(
                root,
                name="zero_cb",
                cu_src=cu_src,
                sym_a="k_ctrl_a",
                sym_b="k_ctrl_b",
                c_abi_params=_CTRL_ONLY_PARAMS,
            )
            cache_p = root / "cache.json"
            res = autotune_bundle(
                bdir,
                rung="r2b_ada",
                rounds=2,
                m_dim=64,
                n_dim=256,
                k_dim=256,
                sm_count=sm_count,
                cache_path=cache_p,
            )
            rr = res["roles"]["e13_role"]
            self.assertEqual(rr["source"], "mirrored_ab")
            self.assertIs(rr["sanity_checked"], False)
            self.assertEqual(rr["checked_buf_count"], 0)
            cache_entries = json.loads(cache_p.read_text(encoding="utf-8"))["entries"]
            exact_k = f"r2b_ada::e13_role::{rr['table_sha256']}::{res['shape_key']}"
            self.assertIn(exact_k, cache_entries)
            self.assertIs(cache_entries[exact_k]["sanity_checked"], False)
            self.assertEqual(cache_entries[exact_k]["checked_buf_count"], 0)


if __name__ == "__main__":
    unittest.main()
