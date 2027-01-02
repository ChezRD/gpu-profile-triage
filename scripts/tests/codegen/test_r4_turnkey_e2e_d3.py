"""Round-4 D3.3 turnkey E2E tests: expanded singleton gate, M1/M64 bucket autotune, M=1 decode FP64, graph update/WHILE, and demo."""
from __future__ import annotations

import copy
import ctypes
import importlib.util
import json
import math
import operator
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_autotune import autotune_bundle, bucket_shape_key  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import compute_table_sha256  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402


def _load_module(path: Path, name: str):
    mod_dir = str(path.parent)
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_mutated_and_verify(base_dir: Path, tmp_root: Path, name: str, manifest: dict, *, profile: str) -> dict:
    mdir = tmp_root / name
    mdir.mkdir(parents=True, exist_ok=True)
    for child in base_dir.iterdir():
        if child.name == "bundle_manifest.json":
            continue
        dst = mdir / child.name
        if not dst.exists():
            dst.symlink_to(child)
    (mdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return verify_bundle(mdir, strict=False, profile=profile)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _build_r2b_bundle(bdir: Path, build_root: Path) -> Path:
    build_cuda = build_root / "build_cuda"
    subprocess.run(
        ["cmake", "-S", str(bdir), "-B", str(build_cuda), "-DCG_TARGET_RUNG=r2b_ada", "-DCG_FATBIN_WITH_PTX=ON"],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_cuda), "--target", "cg_fatbins", "-j4"],
        check=True, capture_output=True, text=True,
    )
    build_rt = build_root / "build_rt"
    subprocess.run(
        [
            "cmake", "-S", str(bdir), "-B", str(build_rt),
            "-DCG_BUILD_CUDA_TARGETS=OFF",
            "-DCMAKE_C_FLAGS=-std=c11 -Wall -Wextra -Werror",
        ],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_rt), "--target", "cg_runtime", "-j4"],
        check=True, capture_output=True, text=True,
    )
    return build_rt / "libcg_runtime.so"


class TurnkeyE2ED3Tests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _root: Path | None = None
    _l2_all_dir: Path | None = None
    _l2_all_man: dict | None = None
    _l2_r2b_dir: Path | None = None
    _l2_r2b_so: Path | None = None
    _cache_p: Path | None = None
    _sm_count: int = 0

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r4_e2e_d3_")
        cls._root = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None
        cls._root = None
        cls._l2_all_dir = None
        cls._l2_all_man = None
        cls._l2_r2b_dir = None
        cls._l2_r2b_so = None
        cls._cache_p = None

    @classmethod
    def _ensure_l2_r2b_built(cls) -> tuple[Path, Path, Path, int]:
        if cls._l2_r2b_dir is not None and cls._l2_r2b_so is not None and cls._cache_p is not None:
            return cls._l2_r2b_dir, cls._l2_r2b_so, cls._cache_p, cls._sm_count
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc") or not shutil.which("cmake") or not shutil.which("gcc"):
            raise unittest.SkipTest("requires live sm_89+ GPU, nvcc, cmake, and gcc")
        assert cls._root is not None
        cls._sm_count = int(dev["sm_count"])
        bdir = cls._root / "l2_r2b"
        man = emit_multirung_bundle(
            out_dir=bdir,
            rungs="r2b_ada",
            fusion_level="L2",
            profile="llm_dense",
            variants="regime",
            verify=True,
            deep_verify=True,
            emit_py_demo=True,
        )
        if not man.get("passed"):
            raise AssertionError(f"L2 r2b_ada emit failed: {man.get('deep_verify')}")
        lib_so = _build_r2b_bundle(bdir, cls._root / "bld_l2_r2b")
        cache_p = bdir / "autotune_cache.json"
        cls._l2_r2b_dir = bdir
        cls._l2_r2b_so = lib_so
        cls._cache_p = cache_p
        return bdir, lib_so, cache_p, cls._sm_count

    def test_01_expanded_bundle_regime_singleton_and_mutants(self) -> None:
        assert self._root is not None
        bdir = self._root / "l2_all9"
        emit_multirung_bundle(
            out_dir=bdir,
            rungs="all",
            fusion_level="L2",
            profile="llm_dense",
            variants="regime",
            verify=False,
        )
        man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
        ok_res = verify_bundle(bdir, strict=False, profile="llm_dense")
        self.assertTrue(ok_res["passed"], f"L2 all-rungs baseline failed: {ok_res['failures']}")

        for rung, role in (
            ("r5_bw_rtx", "proj_fp4_omma"),
            ("r2b_ada", "l2_gate_up_act"),
            ("r2b_ada", "l2_down_resadd_norm"),
            ("r2b_ada", "norm_qk_rope_q"),
        ):
            mut = copy.deepcopy(man)
            rtab = mut["rungs"][rung]["role_tables"][role]
            self.assertGreaterEqual(len(rtab["variants"]), 2, f"{rung}/{role} must have >=2 variants")
            rtab["variants"] = rtab["variants"][:1]
            rtab["table_sha256"] = compute_table_sha256(rtab["variants"])
            res = _write_mutated_and_verify(bdir, self._root, f"mut_sg_{role}", mut, profile="llm_dense")
            self.assertFalse(res["passed"], f"Expected singleton failure for {rung}/{role}")
            self.assertTrue(
                any("BUNDLE_REGIME_SINGLETON" in f and role in f for f in res["failures"]),
                f"Expected BUNDLE_REGIME_SINGLETON for `{role}`, got: {res['failures']}",
            )

    def test_02_live_turnkey_l2_bucketed_autotune_and_routing(self) -> None:
        bdir, lib_so, cache_p, sm_count = self._ensure_l2_r2b_built()
        assert self._root is not None
        r1 = autotune_bundle(bdir, rung="r2b_ada", rounds=2, m_dim=1, n_dim=1024, k_dim=1024, sm_count=sm_count, cache_path=cache_p)
        self.assertTrue(r1["passed"], r1)
        r64 = autotune_bundle(bdir, rung="r2b_ada", rounds=2, m_dim=64, n_dim=1024, k_dim=1024, sm_count=sm_count, cache_path=cache_p)
        self.assertTrue(r64["passed"], r64)

        bv = verify_bundle(bdir, strict=True, check_fatbins=True)
        self.assertTrue(bv["passed"], bv.get("failures"))

        man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
        proj_tab = man["rungs"]["r2b_ada"]["role_tables"]["proj"]
        proj_tsha = str(proj_tab["table_sha256"])
        bk_m1 = bucket_shape_key(1, sm_count)
        bk_m64 = bucket_shape_key(64, sm_count)
        self.assertNotEqual(bk_m1, bk_m64)

        c_entries = json.loads(cache_p.read_text(encoding="utf-8"))["entries"]
        k_b1 = f"r2b_ada::proj::{proj_tsha}::{bk_m1}"
        k_b64 = f"r2b_ada::proj::{proj_tsha}::{bk_m64}"
        k_wild = f"r2b_ada::proj::{proj_tsha}::*"
        self.assertIn(k_b1, c_entries)
        self.assertIn(k_b64, c_entries)
        # R6 safe wildcard policy: multi-regime `proj` must NOT stamp `*`; regime-uniform `attn_decode` still emits `*`.
        self.assertNotIn(k_wild, c_entries, "Multi-regime `proj` must not emit `*` wildcard entry")
        ad_tsha = str(man["rungs"]["r2b_ada"]["role_tables"]["attn_decode"]["table_sha256"])
        k_ad_b1 = f"r2b_ada::attn_decode::{ad_tsha}::{bk_m1}"
        k_ad_wild = f"r2b_ada::attn_decode::{ad_tsha}::*"
        self.assertIn(k_ad_wild, c_entries)
        self.assertEqual(c_entries[k_ad_wild]["winner_symbol"], str(c_entries[k_ad_b1]["winner_symbol"]))
        for kk in (k_b1, k_b64):
            self.assertIs(c_entries[kk]["sanity_checked"], True, f"{kk} missing sanity_checked=True")
            self.assertEqual(c_entries[kk]["non_finite_variants"], [], f"{kk} had non-finite variants")
        w_m1 = str(c_entries[k_b1]["winner_symbol"])
        w_m64 = str(c_entries[k_b64]["winner_symbol"])

        cg_ffi = _load_module(bdir / "bindings" / "python" / "cg_ffi.py", "cg_ffi_d3_live")
        with cg_ffi.CgRuntime(lib_so, bdir, device_id=0, cache_path=str(cache_p)) as rt:
            self.assertEqual(rt.select_variant("proj", 1, 1024, 1024), w_m1)
            self.assertEqual(rt.select_variant("proj", 64, 1024, 1024), w_m64)

        # Deterministic distinct-winner routing proof (kills Pass-1 bucket disable or '*' clobber even if GPU picks same sym).
        proj_syms = [str(v["symbol"]) for v in proj_tab["variants"]]
        self.assertGreaterEqual(len(proj_syms), 2)
        sym_a, sym_b = proj_syms[0], proj_syms[-1]
        self.assertNotEqual(sym_a, sym_b)
        route_cache = self._root / "distinct_route_cache.json"
        route_cache.write_text(
            json.dumps(
                {
                    "schema": "cg_autotune_cache_v1",
                    "entries": {
                        k_b1: {"rung": "r2b_ada", "role": "proj", "table_sha256": proj_tsha, "shape_key": bk_m1, "winner_symbol": sym_a},
                        k_b64: {"rung": "r2b_ada", "role": "proj", "table_sha256": proj_tsha, "shape_key": bk_m64, "winner_symbol": sym_b},
                        k_wild: {"rung": "r2b_ada", "role": "proj", "table_sha256": proj_tsha, "shape_key": "*", "winner_symbol": sym_a},
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        with cg_ffi.CgRuntime(lib_so, bdir, device_id=0, cache_path=str(route_cache)) as rt:
            self.assertEqual(rt.select_variant("proj", 1, 1024, 1024), sym_a)
            self.assertEqual(rt.select_variant("proj", 64, 1024, 1024), sym_b)
            # Non-matching M=512 falls back to '*' wildcard (sym_a, preserved from M=1).
            self.assertEqual(rt.select_variant("proj", 512, 1024, 1024), sym_a)

    def test_03_live_m1_decode_fp64_cosine_and_graph_update_and_while_subgraph(self) -> None:
        bdir, lib_so, cache_p, _sm_count = self._ensure_l2_r2b_built()
        if not cache_p.is_file():
            autotune_bundle(bdir, rung="r2b_ada", rounds=2, m_dim=1, n_dim=1024, k_dim=1024, cache_path=cache_p)
        cg_ffi = _load_module(bdir / "bindings" / "python" / "cg_ffi.py", "cg_ffi_d3_live")
        demo = _load_module(bdir / "bindings" / "python" / "demo_layer_cycle.py", "demo_d3_live")

        n_q, n_kv, hd, ptok, seq_len = 8, 2, 128, 32, 17
        n_prefill = seq_len - 1
        h_dim = n_q * hd
        qkv_dim = (n_q + 2 * n_kv) * hd
        n_grp_h = h_dim // 128
        n_grp_qkv = qkv_dim // 128
        max_pages = (seq_len + 4 + ptok - 1) // ptok
        allocs: list[int] = []

        with cg_ffi.CgRuntime(lib_so, bdir, device_id=0, cache_path=str(cache_p)) as rt:
            def _a(nb: int) -> int:
                p = rt.alloc(max(256, nb))
                allocs.append(p)
                return p

            stream = rt.stream_create()
            gexec = 0
            body_g = 0
            while_exec = 0
            try:
                self.assertTrue(rt.supports_graph_conditionals())
                self.assertTrue(rt.has_role("proj_decode"))
                self.assertTrue(rt.has_role("norm_qk_rope_q"))
                self.assertTrue(rt.has_role("l2_graph_while"))

                model = cg_ffi.CgModelGeom(
                    hidden_size=h_dim, intermediate_size=h_dim, vocab_size=256,
                    n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, n_layers=1,
                    page_tokens=ptok, max_pages_per_layer=max_pages,
                    num_experts=0, top_k=0, kv_page_bytes=8192, resid_elem_bytes=2,
                )
                batch = cg_ffi.CgBatchGeom(
                    max_prefill_tokens=n_prefill, max_decode_batch=1,
                    max_verify_tokens=4, max_seq_len=seq_len + 4,
                    max_split_k=1, max_split_kv=4,
                )
                plan = rt.plan_buffers(model, batch)

                rng = 0xD33D1234CAFE0001
                h_ping_q_a: list[int] = []
                h_ping_sc_a: list[int] = []
                h_ping_q_b: list[int] = []
                h_ping_sc_b: list[int] = []
                h_o_in_q: list[int] = []
                h_o_in_sc: list[float] = []
                h_dn_in_q: list[int] = []
                h_dn_in_sc: list[float] = []
                for _ in range(h_dim):
                    rng, r = demo._splitmix64(rng)
                    h_ping_q_a.append(int(r % 193) - 96)
                    rng, r = demo._splitmix64(rng)
                    h_ping_q_b.append(int(r % 193) - 96)
                    rng, r = demo._splitmix64(rng)
                    h_o_in_q.append(int(r & 63) - 32)
                    rng, r = demo._splitmix64(rng)
                    h_dn_in_q.append(int(r & 63) - 32)
                for _ in range(n_grp_h):
                    rng, r = demo._splitmix64(rng)
                    h_ping_sc_a.append(demo._f32_to_ue8m7_bits(0.015 + 0.004 * float(r & 15)))
                    rng, r = demo._splitmix64(rng)
                    h_ping_sc_b.append(demo._f32_to_ue8m7_bits(0.02 + 0.003 * float(r & 15)))
                h_o_in_sc.append(0.0024)
                h_dn_in_sc.append(0.0031)
                h_gam = [0.85 + 0.02 * (i & 7) for i in range(n_q * hd)]
                h_norm_gam = [0.8 + 0.02 * (i & 7) for i in range(h_dim)]
                h_row_ones = [demo._f32_to_f16_bits(1.0)] * h_dim

                rng, w_qkv_b, ws_qkv_u, _, _ = demo._make_int4_g128_matrix(rng, qkv_dim, h_dim, 0.0625, 0.015625)
                rng, w_o_b, ws_o_u, w_o_s4, ws_o_f32 = demo._make_int4_g128_matrix(rng, h_dim, h_dim, 0.0625, 0.015625)
                rng, w_ffn_b, ws_ffn_u, _, _ = demo._make_int4_g128_matrix(rng, h_dim, h_dim, 0.0625, 0.015625)
                rng, w_dn_b, ws_dn_u, w_dn_s4, ws_dn_f32 = demo._make_int4_g128_matrix(rng, h_dim, h_dim, 0.046875, 0.01171875)

                d_q = _a(n_q * hd)
                d_q_sc_u = _a(n_q * 2)
                d_k = _a(n_kv * hd)
                d_v = _a(n_kv * hd)
                d_k_sc_u = _a(n_kv * 2)
                d_v_sc_u = _a(n_kv * 2)
                d_gam = _a(len(h_gam) * 4)
                d_norm_gam = _a(h_dim * 4)
                d_kmean = _a(n_kv * hd * 4)
                d_pos = _a((seq_len + 4) * 4)
                d_slot = _a((seq_len + 4) * 4)
                d_bt = _a(plan.block_tables_bytes)
                d_act_pg = _a(n_kv * 4)
                d_kv = _a(plan.kv_pages_bytes_per_layer)
                d_kb1 = _a(plan.kv_b1_bytes_per_layer)
                d_part_o = _a(4 * n_q * hd * 4)
                d_part_m = _a(4 * n_q * 4)
                d_part_l = _a(4 * n_q * 4)
                d_ping_q_a = _a(h_dim)
                d_ping_sc_a = _a(n_grp_h * 2)
                d_ping_q_b = _a(h_dim)
                d_ping_sc_b = _a(n_grp_h * 2)
                d_pong_q = _a(max(h_dim, qkv_dim))
                d_pong_sc = _a(max(n_grp_h, n_grp_qkv) * 2)
                d_act_q = _a(h_dim)
                d_act_sc = _a(16)
                d_o_in_q = _a(h_dim)
                d_o_in_sc = _a(16)
                d_dn_in_q = _a(h_dim)
                d_dn_in_sc = _a(16)
                d_w_qkv, d_ws_qkv = _a(len(w_qkv_b)), _a(len(ws_qkv_u) * 2)
                d_w_o, d_ws_o = _a(len(w_o_b)), _a(len(ws_o_u) * 2)
                d_w_ffn, d_ws_ffn = _a(len(w_ffn_b)), _a(len(ws_ffn_u) * 2)
                d_w_dn, d_ws_dn = _a(len(w_dn_b)), _a(len(ws_dn_u) * 2)
                d_row_ones = _a(h_dim * 2)
                d_state = _a(256)
                d_ring = _a(256)
                d_m = _a(256)

                ping_qa_bytes = struct.pack(f"<{h_dim}b", *h_ping_q_a)
                ping_sa_bytes = struct.pack(f"<{n_grp_h}H", *h_ping_sc_a)
                ping_qb_bytes = struct.pack(f"<{h_dim}b", *h_ping_q_b)
                ping_sb_bytes = struct.pack(f"<{n_grp_h}H", *h_ping_sc_b)

                rt.h2d(d_gam, struct.pack(f"<{len(h_gam)}f", *h_gam))
                rt.h2d(d_norm_gam, struct.pack(f"<{h_dim}f", *h_norm_gam))
                rt.h2d(d_o_in_q, struct.pack(f"<{h_dim}b", *h_o_in_q))
                rt.h2d(d_o_in_sc, struct.pack("<f", h_o_in_sc[0]))
                rt.h2d(d_dn_in_q, struct.pack(f"<{h_dim}b", *h_dn_in_q))
                rt.h2d(d_dn_in_sc, struct.pack("<f", h_dn_in_sc[0]))
                rt.h2d(d_w_qkv, w_qkv_b)
                rt.h2d(d_ws_qkv, struct.pack(f"<{len(ws_qkv_u)}H", *ws_qkv_u))
                rt.h2d(d_w_o, w_o_b)
                rt.h2d(d_ws_o, struct.pack(f"<{len(ws_o_u)}H", *ws_o_u))
                rt.h2d(d_w_ffn, w_ffn_b)
                rt.h2d(d_ws_ffn, struct.pack(f"<{len(ws_ffn_u)}H", *ws_ffn_u))
                rt.h2d(d_w_dn, w_dn_b)
                rt.h2d(d_ws_dn, struct.pack(f"<{len(ws_dn_u)}H", *ws_dn_u))
                rt.h2d(d_row_ones, struct.pack(f"<{h_dim}H", *h_row_ones))
                rt.memset_zero(d_kmean, n_kv * hd * 4)
                rt.memset_zero(d_q, n_q * hd)
                rt.memset_zero(d_q_sc_u, n_q * 2)
                rt.memset_zero(d_k, n_kv * hd)
                rt.memset_zero(d_v, n_kv * hd)
                rt.memset_zero(d_k_sc_u, n_kv * 2)
                rt.memset_zero(d_v_sc_u, n_kv * 2)
                rt.h2d(d_pos, struct.pack(f"<{seq_len + 4}i", *range(seq_len + 4)))
                rt.h2d(d_slot, struct.pack(f"<{seq_len + 4}i", *range(seq_len + 4)))
                h_bt = [max_pages - 1 - lp for _ in range(n_kv) for lp in range(max_pages)]
                rt.h2d(d_bt, struct.pack(f"<{len(h_bt)}i", *h_bt))
                rt.h2d(d_act_pg, struct.pack(f"<{n_kv}i", *([max_pages] * n_kv)))
                rt.memset_zero(d_kv, plan.kv_pages_bytes_per_layer)
                rt.memset_zero(d_kb1, plan.kv_b1_bytes_per_layer)

                lw = cg_ffi.CgLayerWeights(
                    norm_attn_gamma=d_norm_gam, norm_ffn_gamma=d_norm_gam,
                    qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_kmean,
                    w_qkv=cg_ffi.CgWeightDesc(data_ptr=d_w_qkv, aux_ptr=d_ws_qkv, scales_ptr=d_row_ones),
                    w_o=cg_ffi.CgWeightDesc(data_ptr=d_w_o, aux_ptr=d_ws_o, scales_ptr=d_row_ones),
                    w_ffn=cg_ffi.CgWeightDesc(data_ptr=d_w_ffn, aux_ptr=d_ws_ffn, scales_ptr=d_row_ones),
                    w_down=cg_ffi.CgWeightDesc(data_ptr=d_w_dn, aux_ptr=d_ws_dn, scales_ptr=d_row_ones),
                )
                kv_dec = cg_ffi.CgKvView(
                    kv_pages=d_kv, k_b1=d_kb1, block_tables=d_bt,
                    slot_mapping=d_slot + n_prefill * 4, active_pages=d_act_pg,
                    pos=d_pos + n_prefill * 4, max_pages=max_pages, page_tokens=ptok, rotary_dim=hd,
                )
                sc_a = cg_ffi.CgLayerScratch(
                    ping_q=d_ping_q_a, ping_scales=d_ping_sc_a, pong_q=d_pong_q, pong_scales=d_pong_sc,
                    act_q=d_act_q, act_scale_f32=d_act_sc,
                    o_in_q=d_o_in_q, o_in_scale_f32=d_o_in_sc,
                    down_in_q=d_dn_in_q, down_in_scale_f32=d_dn_in_sc,
                    k_in=d_k, v_in=d_v, k_scales_in=d_k_sc_u, v_scales_in=d_v_sc_u,
                    q_q=d_q, q_scales_ue8m7=d_q_sc_u,
                    part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                )
                sc_b = cg_ffi.CgLayerScratch(
                    ping_q=d_ping_q_b, ping_scales=d_ping_sc_b, pong_q=d_pong_q, pong_scales=d_pong_sc,
                    act_q=d_act_q, act_scale_f32=d_act_sc,
                    o_in_q=d_o_in_q, o_in_scale_f32=d_o_in_sc,
                    down_in_q=d_dn_in_q, down_in_scale_f32=d_dn_in_sc,
                    k_in=d_k, v_in=d_v, k_scales_in=d_k_sc_u, v_scales_in=d_v_sc_u,
                    q_q=d_q, q_scales_ue8m7=d_q_sc_u,
                    part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                )
                st_dec = cg_ffi.CgStepDesc(
                    n_tokens=1, seq_len=seq_len, prefix_len=n_prefill,
                    hidden_size=h_dim, intermediate_size=h_dim,
                    n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1,
                    split_kv=1, split_k=1, eps=1e-6, inv_sqrt_d=1.0 / math.sqrt(float(hd)), mix_scale=1.0,
                    neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / float(hd),
                )

                # (c) M=1 eager decode (proj_decode i8_ue8m7 + norm_qk_rope_q + norm_qk_rope_kv + attn_decode) + FP64 cosine >= 0.995
                rt.h2d(d_ping_q_a, ping_qa_bytes)
                rt.h2d(d_ping_sc_a, ping_sa_bytes)
                rt.exec_decode(lw, kv_dec, sc_a, st_dec)
                rt.sync()
                q_after = rt.d2h(d_q, n_q * hd)
                q_sc_after = struct.unpack(f"<{n_q}H", rt.d2h(d_q_sc_u, n_q * 2))
                self.assertTrue(any(q_after), "norm_qk_rope_q left q_q all zeros")
                self.assertTrue(all(math.isfinite(demo._ue8m7_bits_to_f32(b)) for b in q_sc_after))
                self.assertTrue(any(b != 0 for b in q_sc_after))

                eager_qa = rt.d2h(d_ping_q_a, h_dim)
                eager_sa = rt.d2h(d_ping_sc_a, n_grp_h * 2)
                gpu_q_a = list(struct.unpack(f"<{h_dim}b", eager_qa))
                gpu_sc_a = list(struct.unpack(f"<{n_grp_h}H", eager_sa))
                gpu_f_a = [float(gpu_q_a[n]) * demo._ue8m7_bits_to_f32(gpu_sc_a[n >> 7]) for n in range(h_dim)]

                mid_f = demo._gemv_int4_g128_res_ref_fp64(
                    w_o_s4, ws_o_f32, h_o_in_q, h_o_in_sc[0], h_ping_q_a, h_ping_sc_a, 1.0,
                )
                mid_q, mid_sc = demo._quant_i8_ue8m7_row(mid_f, n_grp_h)
                ref_f = demo._gemv_int4_g128_res_ref_fp64(
                    w_dn_s4, ws_dn_f32, h_dn_in_q, h_dn_in_sc[0], mid_q, mid_sc, 1.0,
                )
                cos_a = _cosine_sim(gpu_f_a, ref_f)
                self.assertGreaterEqual(cos_a, 0.995, f"M=1 decode FP64 cosine={cos_a:.6f} < 0.995")
                # Sanity check non-trivial reference values
                self.assertGreater(sum(map(operator.mul, ref_f, ref_f)), 1.0)

                # (d1) Live graph_update_from_capture: buffer A -> buffer B in-place (reinst == False)
                rt.h2d(d_ping_q_b, ping_qb_bytes)
                rt.h2d(d_ping_sc_b, ping_sb_bytes)
                rt.exec_decode(lw, kv_dec, sc_b, st_dec)
                rt.sync()
                eager_qb = rt.d2h(d_ping_q_b, h_dim)
                eager_sb = rt.d2h(d_ping_sc_b, n_grp_h * 2)

                rt.h2d(d_ping_q_a, ping_qa_bytes)
                rt.h2d(d_ping_sc_a, ping_sa_bytes)
                gexec = rt.exec_decode_capture_graph(lw, kv_dec, sc_a, st_dec, stream)
                rt.sync(stream)

                rt.graph_begin_capture(stream)
                rc_cap = rt._lib.cg_exec_layer_decode(
                    rt._ctx, ctypes.byref(lw), ctypes.byref(kv_dec),
                    ctypes.byref(sc_b), ctypes.byref(st_dec), ctypes.c_void_p(stream),
                )
                self.assertEqual(rc_cap, 0)
                u_rc, reinst = rt.graph_update_from_capture(gexec, stream)
                self.assertEqual(u_rc, 0)
                self.assertIs(reinst, False)

                rt.memset_zero(d_ping_q_a, h_dim)
                rt.memset_zero(d_ping_sc_a, n_grp_h * 2)
                rt.h2d(d_ping_q_b, ping_qb_bytes)
                rt.h2d(d_ping_sc_b, ping_sb_bytes)
                rt.sync()
                rt.graph_launch(gexec, stream)
                rt.sync(stream)
                self.assertEqual(rt.d2h(d_ping_q_b, h_dim), eager_qb)
                self.assertEqual(rt.d2h(d_ping_sc_b, n_grp_h * 2), eager_sb)
                self.assertEqual(rt.d2h(d_ping_q_a, h_dim), bytes(h_dim), "buffer A must stay untouched after update to B")

                # (d2) Live graph_while_build_subgraph: 3-iteration Conditional WHILE embedding captured layer decode
                n_iters = 3
                seed = 0x5A17C3D1
                while_desc = cg_ffi.CgL2WhileDesc(
                    state_ptr=d_state, ring_out_ptr=d_ring, d_m_ptr=d_m, ring_cap=n_iters,
                )
                step_sym = rt.select_variant("l2_graph_while", 1, 1, 1)
                ctrl_sym = f"{step_sym}_ctrl"

                # 3-step eager reference
                rt.h2d(d_ping_q_a, ping_qa_bytes)
                rt.h2d(d_ping_sc_a, ping_sa_bytes)
                rt.h2d(d_state, struct.pack("<iiiiI", 0, n_iters, 0, 1, seed))
                rt.memset_zero(d_ring, 256)
                rt.h2d(d_m, struct.pack("<i", 5))
                for _ in range(n_iters):
                    rt.exec_decode(lw, kv_dec, sc_a, st_dec)
                    rt.exec_l2_while_step(while_desc, None)
                rt.sync()
                ref_wq = rt.d2h(d_ping_q_a, h_dim)
                ref_ws = rt.d2h(d_ping_sc_a, n_grp_h * 2)
                ref_st = rt.d2h(d_state, 20)

                # Capture 1 iteration raw subgraph (decode + l2_while_step), embed in Conditional WHILE, destroy raw
                rt.graph_begin_capture(stream)
                rc_d = rt._lib.cg_exec_layer_decode(
                    rt._ctx, ctypes.byref(lw), ctypes.byref(kv_dec),
                    ctypes.byref(sc_a), ctypes.byref(st_dec), ctypes.c_void_p(stream),
                )
                self.assertEqual(rc_d, 0)
                rt.exec_l2_while_step(while_desc, stream)
                body_g = rt.graph_end_capture_raw(stream)
                self.assertGreater(body_g, 0)

                ctrl_args = [ctypes.c_uint64(d_state), ctypes.c_uint64(0)]
                while_exec = rt.graph_while_build_subgraph(
                    body_g, "l2_graph_while", ctrl_sym, ctrl_args,
                    ctrl_handle_idx=1, default_launch_value=1,
                )
                rt.graph_raw_destroy(body_g)
                body_g = 0

                rt.h2d(d_ping_q_a, ping_qa_bytes)
                rt.h2d(d_ping_sc_a, ping_sa_bytes)
                rt.h2d(d_state, struct.pack("<iiiiI", 0, n_iters, 0, 1, seed))
                rt.memset_zero(d_ring, 256)
                rt.h2d(d_m, struct.pack("<i", 5))
                rt.sync()
                rt.graph_launch(while_exec, stream)
                rt.sync(stream)

                self.assertEqual(rt.d2h(d_ping_q_a, h_dim), ref_wq)
                self.assertEqual(rt.d2h(d_ping_sc_a, n_grp_h * 2), ref_ws)
                self.assertEqual(rt.d2h(d_state, 20), ref_st)
                self.assertEqual(struct.unpack("<iiiiI", ref_st)[0], n_iters)
            finally:
                if while_exec:
                    rt.graph_destroy(while_exec)
                if body_g:
                    rt.graph_raw_destroy(body_g)
                if gexec:
                    rt.graph_destroy(gexec)
                if stream:
                    rt.stream_destroy(stream)
                for p in reversed(allocs):
                    rt.free(p)

    def test_04_live_demo_layer_cycle_subprocess_and_plant_fault(self) -> None:
        bdir, lib_so, cache_p, _sm_count = self._ensure_l2_r2b_built()
        if not cache_p.is_file():
            autotune_bundle(bdir, rung="r2b_ada", rounds=2, m_dim=1, n_dim=1024, k_dim=1024, cache_path=cache_p)
        demo_py = bdir / "bindings" / "python" / "demo_layer_cycle.py"
        ok_r = subprocess.run(
            [
                sys.executable, str(demo_py),
                "--bundle-dir", str(bdir), "--lib", str(lib_so),
                "--autotune-cache", str(cache_p),
                "--seq-len", "17", "--verify-fp64",
            ],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(ok_r.returncode, 0, ok_r.stdout + ok_r.stderr)
        for tok in ("DEMO_LAYER_CYCLE: PASS", "graph_replay=1", "cache_loaded=1", "proj_m1=", "proj_m64=", "dec_cos="):
            self.assertIn(tok, ok_r.stdout, f"missing `{tok}` in demo stdout: {ok_r.stdout}")

        pf_r = subprocess.run(
            [
                sys.executable, str(demo_py),
                "--bundle-dir", str(bdir), "--lib", str(lib_so),
                "--autotune-cache", str(cache_p),
                "--seq-len", "17", "--verify-fp64", "--plant-fault",
            ],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(pf_r.returncode, 2, pf_r.stdout + pf_r.stderr)


if __name__ == "__main__":
    unittest.main()
