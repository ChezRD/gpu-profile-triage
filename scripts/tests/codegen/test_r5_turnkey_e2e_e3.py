"""Round 5 E3.3 live RTX 4060 Ti turnkey E2E release proof."""
from __future__ import annotations

import copy
import ctypes
import importlib.util
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
BINDINGS_DIR = SKILL_DIR / "templates" / "common" / "bindings" / "python"
DEMO_PY_TMPL = BINDINGS_DIR / "demo_layer_cycle.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_autotune import autotune_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle import MODEL_TRAIT_SCHEMA  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_codec_registry import BUNDLE_PROFILE_REQUIREMENTS  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402


def _load_bundle_module(bundle_dir: Path, filename: str, mod_name: str):
    py_dir = bundle_dir / "bindings" / "python"
    src_dir = py_dir if (py_dir / filename).is_file() else BINDINGS_DIR
    orig_path = list(sys.path)
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    try:
        spec = importlib.util.spec_from_file_location(mod_name, src_dir / filename)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = orig_path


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


class TurnkeyE2eE3Tests(unittest.TestCase):
    @staticmethod
    def _require_live_sm89() -> tuple[str, int]:
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise unittest.SkipTest("nvcc required for live RTX 4060 Ti E2E tests")
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise unittest.SkipTest("live sm_89+ GPU required")
        return nvcc, int(dev["sm_count"])

    def test_01_all_profiles_24_quants_mla_fwht128_and_train_orphan_gate(self) -> None:
        """All 12 profiles, 24+ weight_quant traits, attn=mla, and rot=fwht128 pass --rungs all --variants regime."""
        profiles = sorted(BUNDLE_PROFILE_REQUIREMENTS)
        self.assertEqual(len(profiles), 12, f"Expected 12 profiles, got {profiles}")
        wqs = list(MODEL_TRAIT_SCHEMA["weight_quant"])
        self.assertGreaterEqual(len(wqs), 49, f"Expected >= 49 weight_quant traits, got {len(wqs)}")

        with tempfile.TemporaryDirectory(prefix="cg_r5_e33_mat_") as td:
            root = Path(td)
            failures: list[tuple[str, list[str]]] = []

            for prof in profiles:
                bdir = root / f"prof_{prof}"
                emit_multirung_bundle(
                    out_dir=bdir,
                    rungs="all",
                    profile=prof,
                    variants="regime",
                    verify=False,
                )
                vres = verify_bundle(bdir, strict=False, profile=prof)
                if not vres["passed"]:
                    failures.append((f"profile={prof}", list(vres["failures"])))

                if prof == "train_full":
                    man_tr = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
                    tr_spec = {r for r in man_tr["roles_spec"] if r.startswith("train_")}
                    tr_steps = {s["role"] for s in (man_tr["pipeline_graph"]["steps"].get("train") or [])}
                    self.assertEqual(len(tr_spec), 15, f"Expected 15 train_* roles: {sorted(tr_spec)}")
                    self.assertEqual(tr_steps, tr_spec, f"Unwired train_* roles: {sorted(tr_spec - tr_steps)}")

                    # M3: removing one train_* role from steps["train"] must fail with zero train_ orphan bypass.
                    mut_tr = copy.deepcopy(man_tr)
                    drop_role = min(tr_spec)
                    mut_tr["pipeline_graph"]["steps"]["train"] = [
                        st for st in mut_tr["pipeline_graph"]["steps"]["train"]
                        if st.get("role") != drop_role
                    ]
                    mut_dir = _write_mutated_bundle(bdir, root, "train_orphan_mut", mut_tr)
                    mut_res = verify_bundle(mut_dir, strict=False, profile="train_full")
                    self.assertFalse(mut_res["passed"], f"Dropping {drop_role} must fail orphan gate")
                    self.assertTrue(
                        any("BUNDLE_PIPELINE_ORPHAN_ROLE" in f and drop_role in f for f in mut_res["failures"]),
                        f"Expected BUNDLE_PIPELINE_ORPHAN_ROLE for {drop_role}, got: {mut_res['failures']}",
                    )

                if prof == "llm_speculative":
                    man_sp = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
                    sp_edges = {
                        (e["from_role"], e["from_param"], e["to_role"], e["to_param"])
                        for e in man_sp["pipeline_graph"]["edges"]
                    }
                    self.assertIn(("retrieve_2stage", "out_page_ids", "attn_verify", "block_tables"), sp_edges)
                    self.assertIn(("retrieve_2stage", "out_page_ids", "attn_verify_imma", "block_tables"), sp_edges)
                    r2s_kvc = man_sp["roles_spec"]["retrieve_2stage"]["kv_contract"]
                    self.assertEqual(r2s_kvc.get("kv_pack"), "paged_4k")

            for wq in wqs:
                bdir = root / f"wq_{wq}"
                emit_multirung_bundle(
                    out_dir=bdir,
                    rungs="all",
                    profile="llm_dense",
                    model_traits=f"weight_quant={wq}",
                    variants="regime",
                    verify=False,
                )
                vres = verify_bundle(bdir, strict=False, profile="llm_dense")
                if not vres["passed"]:
                    failures.append((f"weight_quant={wq}", list(vres["failures"])))

            for extra_label, traits in (("attn=mla", "attn=mla"), ("rot=fwht128", "rot=fwht128")):
                bdir = root / f"tr_{extra_label.replace('=', '_')}"
                emit_multirung_bundle(
                    out_dir=bdir,
                    rungs="all",
                    profile="llm_dense",
                    model_traits=traits,
                    variants="regime",
                    verify=False,
                )
                vres = verify_bundle(bdir, strict=False, profile="llm_dense")
                if not vres["passed"]:
                    failures.append((extra_label, list(vres["failures"])))

            self.assertEqual(failures, [], f"Matrix verify_bundle failures: {failures}")

    _l2_tmp: tempfile.TemporaryDirectory[str] | None = None
    _l2_tune: tuple[dict, dict, str] | None = None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._l2_tmp is not None:
            cls._l2_tmp.cleanup()
            cls._l2_tmp = None
        cls._l2_tune = None

    @classmethod
    def _ensure_l2_autotune(cls, sm_count: int) -> tuple[dict, dict, str]:
        if cls._l2_tune is not None:
            return cls._l2_tune
        cls._l2_tmp = tempfile.TemporaryDirectory(prefix="cg_r5_e33_tune_")
        root = Path(cls._l2_tmp.name)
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
        bres = build_bundle(bdir, rungs="r2b_ada")
        if not bres["passed"]:
            raise AssertionError(f"build_bundle failed: {bres.get('failures')}")
        tres = autotune_bundle(
            bdir,
            rung="r2b_ada",
            rounds=2,
            m_dim=64,
            n_dim=1024,
            k_dim=1024,
            sm_count=sm_count,
            cache_path=cache_p,
        )
        cache_entries = json.loads(cache_p.read_text(encoding="utf-8"))["entries"]
        cls._l2_tune = (tres, cache_entries, str(tres["shape_key"]))
        return cls._l2_tune

    def test_02a_live_llm_dense_l2_attn_verify_nonzero_active_pages(self) -> None:
        """M1: Live RTX 4060 Ti attn_verify yields non-zero outputs & valid timings (active_pages/tree_mask init)."""
        _nvcc, sm_count = self._require_live_sm89()
        tres, _cache_entries, _shape_key = self._ensure_l2_autotune(sm_count)
        self.assertTrue(tres["passed"])
        rr = tres["roles"]["attn_verify"]
        self.assertEqual(rr["source"], "mirrored_ab", f"attn_verify fell back: {rr}")
        self.assertEqual(rr["non_finite_variants"], [], f"attn_verify unexpected non-finite/zero: {rr}")
        self.assertTrue(rr["median_ms"], f"attn_verify missing timings: {rr}")
        for sym, val in rr["median_ms"].items():
            self.assertTrue(math.isfinite(val) and val > 0.0, f"attn_verify/{sym} invalid timing {val}")

    def test_02b_live_llm_dense_l2_hot_roles_sanity_checked(self) -> None:
        """M2: Live RTX 4060 Ti bundle-autotune reports sanity_checked==True & checked_buf_count>=1 on all 8 hot L2 roles."""
        _nvcc, sm_count = self._require_live_sm89()
        hot_roles = (
            "proj",
            "proj_decode",
            "proj_s4",
            "attn_prefill",
            "attn_verify",
            "l2_gate_up_act",
            "norm_qk_rope_q",
            "embed_lookup",
        )
        tres, cache_entries, shape_key = self._ensure_l2_autotune(sm_count)
        self.assertTrue(tres["passed"])
        for role in hot_roles:
            rr = tres["roles"][role]
            self.assertEqual(rr["source"], "mirrored_ab", f"{role} fell back: {rr}")
            self.assertIs(rr["sanity_checked"], True, f"{role} sanity_checked != True: {rr}")
            self.assertGreaterEqual(int(rr["checked_buf_count"]), 1, f"{role} checked_buf_count < 1: {rr}")
            self.assertEqual(rr["non_finite_variants"], [], f"{role} unexpected non-finite/zero: {rr}")
            self.assertTrue(rr["median_ms"], f"{role} missing timings: {rr}")
            for sym, val in rr["median_ms"].items():
                self.assertTrue(math.isfinite(val) and val > 0.0, f"{role}/{sym} invalid timing {val}")
            exact_k = f"r2b_ada::{role}::{rr['table_sha256']}::{shape_key}"
            self.assertIn(exact_k, cache_entries)
            self.assertIs(cache_entries[exact_k]["sanity_checked"], True)
            self.assertGreaterEqual(int(cache_entries[exact_k]["checked_buf_count"]), 1)

    def test_03_live_while_prefill_update_spec_step_and_demo_e2e(self) -> None:
        """Live RTX 4060 Ti Conditional WHILE, prefill update, spec_step, and attn_verify:i8_ue8m7 demo E2E."""
        self._require_live_sm89()
        with tempfile.TemporaryDirectory(prefix="cg_r5_e33_rt_") as td:
            root = Path(td)
            # A. llm_dense L2: WHILE 3-token loop + prefill_update_graph + demo_layer_cycle.py (i8_ue8m7 attn_verify)
            bdir = root / "dense_l2"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="llm_dense",
                fusion_level="L2",
                variants="1",
                verify=False,
                emit_py_demo=True,
            )
            br = build_bundle(bdir, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            demo_mod = _load_bundle_module(bdir, "demo_layer_cycle.py", "demo_e33")
            self.assertEqual(demo_mod._detect_attn_i8_modes(bdir), (True, True))

            demo_script = bdir / "bindings" / "python" / "demo_layer_cycle.py"
            if not demo_script.is_file():
                demo_script = DEMO_PY_TMPL
            ok_demo = subprocess.run(
                [sys.executable, str(demo_script), "--bundle-dir", str(bdir), "--verify-fp64"],
                capture_output=True, text=True, check=False, timeout=120,
            )
            self.assertEqual(ok_demo.returncode, 0, f"demo failed:\n{ok_demo.stdout}\n{ok_demo.stderr}")
            self.assertIn("DEMO_LAYER_CYCLE: PASS", ok_demo.stdout)

            # M4: --plant-fault must fail non-zero.
            pf_demo = subprocess.run(
                [sys.executable, str(demo_script), "--bundle-dir", str(bdir), "--verify-fp64", "--plant-fault"],
                capture_output=True, text=True, check=False, timeout=120,
            )
            self.assertNotEqual(pf_demo.returncode, 0, f"--plant-fault passed unexpectedly:\n{pf_demo.stdout}")
            self.assertIn("DEMO_LAYER_CYCLE: FAIL", pf_demo.stderr)

            cg_ffi = _load_bundle_module(bdir, "cg_ffi.py", "cg_ffi_e33_l2")
            n_tok, hidden, n_qh, n_kvh, head_dim = 1, 128, 2, 2, 128
            seq_len, max_pages, vocab_size, k_dim_lm = 32, 4, 256, 128
            embed_row_bytes = hidden
            out_q_bytes = n_tok * n_qh * head_dim
            out_sc_bytes = n_tok * n_qh * 2
            in_kv_elems = seq_len * n_kvh * head_dim
            in_kv_sc = seq_len * n_kvh

            with cg_ffi.CgRuntime(br["runtime_so"], bdir, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                while_gexec = 0
                pf_gexec = 0
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    d_ping_q, d_ping_sc = _a(hidden * 4), _a(256)
                    d_pong_a, d_sc_a = _a(out_q_bytes * 4), _a(out_sc_bytes * 4)
                    d_pong_b, d_sc_b = _a(out_q_bytes * 4), _a(out_sc_bytes * 4)
                    d_act_q, d_act_sc, d_gam = _a(hidden * 4), _a(256), _a(head_dim * 4)
                    d_q_q, d_q_sc, d_q_sc_f32 = _a(n_qh * head_dim * 4), _a(256), _a(n_qh * 4 * 4)
                    d_part_o, d_part_m, d_part_l = _a(n_qh * head_dim * 4), _a(256), _a(256)
                    d_kv_pg, d_k_b1 = _a(n_kvh * max_pages * 8192), _a(n_kvh * seq_len * (head_dim // 32) * 4)
                    d_bt, d_pos, d_sm = _a(256), _a(seq_len * 4), _a(seq_len * 4)
                    d_k_in, d_v_in = _a(in_kv_elems), _a(in_kv_elems)
                    d_k_sc, d_v_sc = _a(in_kv_sc * 2), _a(in_kv_sc * 2)
                    d_k_sc_f32, d_v_sc_f32 = _a(in_kv_sc * 4), _a(in_kv_sc * 4)
                    d_k_mean = _a(n_kvh * head_dim * 4)
                    d_state, d_ring, d_m = _a(256), _a(256), _a(256)
                    d_tok_ids, d_embed_tbl = _a(16), _a(vocab_size * embed_row_bytes)
                    d_embed_y, d_embed_sc = _a(hidden), _a(16)
                    d_lm_w, d_lm_wsc = _a(vocab_size * k_dim_lm), _a(vocab_size * (k_dim_lm // 32) * 2)
                    d_lm_bound, d_lm_x, d_lm_xsc = _a(vocab_size * 4), _a(k_dim_lm), _a(k_dim_lm // 32 * 4)
                    d_lm_seed, d_lm_val, d_lm_idx = _a(16), _a(64), _a(64)
                    d_logits, d_out_tok = _a(vocab_size * 4), _a(16)

                    rt.h2d(d_ping_q, bytes((((i * 13 + 3) % 61) - 30) & 0xFF for i in range(hidden * 4)))
                    rt.h2d(d_ping_sc, struct.pack("<4H", 0x3F80, 0x3F80, 0x3F80, 0x3F80))
                    rt.h2d(d_gam, struct.pack(f"<{head_dim}f", *[0.5 + 0.004 * (i % 32) for i in range(head_dim)]))
                    rt.h2d(d_q_q, bytes((((i * 11 + 7) % 51) - 25) & 0xFF for i in range(n_qh * head_dim * 4)))
                    rt.h2d(d_q_sc, struct.pack(f"<{n_qh * 4}H", *([0x3F80] * (n_qh * 4))))
                    rt.h2d(d_q_sc_f32, struct.pack(f"<{n_qh * 4}f", *([0.25] * (n_qh * 4))))
                    rt.h2d(d_k_in, bytes((((i * 7 + 3) % 41) - 20) & 0xFF for i in range(in_kv_elems)))
                    rt.h2d(d_v_in, bytes((((i * 5 + 9) % 41) - 20) & 0xFF for i in range(in_kv_elems)))
                    rt.h2d(d_k_sc, struct.pack(f"<{in_kv_sc}H", *([0x3F80] * in_kv_sc)))
                    rt.h2d(d_v_sc, struct.pack(f"<{in_kv_sc}H", *([0x3F80] * in_kv_sc)))
                    rt.h2d(d_k_sc_f32, struct.pack(f"<{in_kv_sc}f", *([0.25] * in_kv_sc)))
                    rt.h2d(d_v_sc_f32, struct.pack(f"<{in_kv_sc}f", *([0.25] * in_kv_sc)))
                    rt.h2d(d_pos, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(d_sm, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(d_bt, struct.pack(f"<{n_kvh * max_pages}i", *[i % max_pages for i in range(n_kvh * max_pages)]))
                    rt.h2d(d_tok_ids, struct.pack("<i", 7))
                    rt.h2d(d_embed_tbl, bytes(((i * 29 + 11) % 73) & 0xFF for i in range(vocab_size * embed_row_bytes)))
                    rt.h2d(d_lm_w, bytes((i * 17 + 3) & 0xFF for i in range(vocab_size * k_dim_lm)))
                    rt.h2d(d_lm_wsc, struct.pack(f"<{vocab_size * (k_dim_lm // 32)}H", *([0x3C00] * (vocab_size * (k_dim_lm // 32)))))
                    rt.h2d(d_lm_bound, struct.pack(f"<{vocab_size}f", *([10.0] * vocab_size)))
                    rt.h2d(d_lm_x, bytes(((i * 5 + 1) % 31) & 0xFF for i in range(k_dim_lm)))
                    rt.h2d(d_lm_xsc, struct.pack(f"<{k_dim_lm // 32}f", *([0.25] * (k_dim_lm // 32))))
                    rt.h2d(d_lm_seed, struct.pack("<f", -1e9))
                    logits_host = [-5.0 + 0.01 * (i % 50) for i in range(vocab_size)]
                    logits_host[191] = 42.0
                    rt.h2d(d_logits, struct.pack(f"<{vocab_size}f", *logits_host))

                    w = cg_ffi.CgLayerWeights(norm_attn_gamma=d_gam, qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_k_mean)
                    kv = cg_ffi.CgKvView(kv_pages=d_kv_pg, k_b1=d_k_b1, block_tables=d_bt, slot_mapping=d_sm, pos=d_pos, max_pages=max_pages, page_tokens=32, rotary_dim=64)
                    step = cg_ffi.CgStepDesc(
                        n_tokens=1, seq_len=seq_len, hidden_size=hidden, intermediate_size=hidden,
                        n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim, batch_size=1, split_kv=1, split_k=1,
                        eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim), mix_scale=1.0,
                        neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / head_dim,
                    )
                    sc_a = cg_ffi.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=d_pong_a, pong_scales=d_sc_a,
                        act_q=d_act_q, act_scale_f32=d_act_sc, k_in=d_k_in, v_in=d_v_in,
                        k_scales_in=d_k_sc, v_scales_in=d_v_sc, q_q=d_q_q, q_scales_ue8m7=d_q_sc,
                        q_scales_f32=d_q_sc_f32, k_scales_f32=d_k_sc_f32, v_scales_f32=d_v_sc_f32,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                    )
                    sc_b = cg_ffi.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=d_pong_b, pong_scales=d_sc_b,
                        act_q=d_act_q, act_scale_f32=d_act_sc, k_in=d_k_in, v_in=d_v_in,
                        k_scales_in=d_k_sc, v_scales_in=d_v_sc, q_q=d_q_q, q_scales_ue8m7=d_q_sc,
                        q_scales_f32=d_q_sc_f32, k_scales_f32=d_k_sc_f32, v_scales_f32=d_v_sc_f32,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                    )
                    tdesc = cg_ffi.CgTokenStepDesc(
                        layer_w=ctypes.addressof(w), kv=ctypes.addressof(kv), sc=ctypes.addressof(sc_a), step=ctypes.addressof(step),
                        token_ids=d_tok_ids, table_bytes=d_embed_tbl, embed_y_out=d_embed_y, embed_y_scales=d_embed_sc,
                        lm_w_q_u4=d_lm_w, lm_w_scales_f16=d_lm_wsc, lm_w_row_bound=d_lm_bound,
                        lm_x_q_u4=d_lm_x, lm_x_scales=d_lm_xsc, lm_seed_best_ptr=d_lm_seed,
                        lm_out_cta_val=d_lm_val, lm_out_cta_idx=d_lm_idx, logits=d_logits, out_token_ids=d_out_tok,
                        rng_seed=98765, step_offset=0, n_tokens=1, n_batch=1, vocab_size=vocab_size, d_dim=hidden,
                        row_bytes=embed_row_bytes, embed_fmt=0, lm_k_dim=k_dim_lm, lm_grid_x=4, lm_x_norm=1.0,
                        hist_len=0, inv_temp=1.0, rep_penalty=1.0, freq_penalty=0.0, pres_penalty=0.0,
                        top_k=1, top_p=1.0, min_p=0.0, rectifier_pen=0.0, repeat_triggered=0,
                    )
                    wdesc = cg_ffi.CgL2WhileDesc(state_ptr=d_state, ring_out_ptr=d_ring, d_m_ptr=d_m, ring_cap=4)
                    seed, max_steps = 0x51A7F00D, 3

                    def _reset_while() -> None:
                        for p, nb in (
                            (d_kv_pg, n_kvh * max_pages * 8192), (d_k_b1, n_kvh * seq_len * (head_dim // 32) * 4),
                            (d_embed_y, hidden), (d_pong_a, out_q_bytes), (d_sc_a, out_sc_bytes),
                            (d_lm_val, 16), (d_lm_idx, 16), (d_out_tok, 16), (d_ring, 256),
                        ):
                            rt.memset_zero(p, nb)
                        rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 1, seed))
                        rt.h2d(d_m, struct.pack("<i", 17))
                        rt.sync()

                    _reset_while()
                    for _ in range(max_steps):
                        rt.exec_token_step(tdesc, stream)
                        rt.exec_l2_while_step(wdesc, stream)
                    rt.sync(stream)
                    ref_embed = rt.d2h(d_embed_y, hidden)
                    ref_pq, ref_ps = rt.d2h(d_pong_a, out_q_bytes), rt.d2h(d_sc_a, out_sc_bytes)
                    ref_tok, ref_st, ref_ring = rt.d2h(d_out_tok, 4), rt.d2h(d_state, 20), rt.d2h(d_ring, max_steps * 4)
                    self.assertNotEqual(ref_embed, bytes(hidden))
                    self.assertNotEqual(ref_pq, bytes(out_q_bytes))
                    self.assertEqual(struct.unpack("<i", ref_tok)[0], 191)

                    _reset_while()
                    while_gexec = rt.exec_token_step_while_build_graph(tdesc, wdesc, stream)
                    self.assertGreater(while_gexec, 0)
                    rt.graph_launch(while_gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_embed_y, hidden), ref_embed)
                    self.assertEqual(rt.d2h(d_pong_a, out_q_bytes), ref_pq)
                    self.assertEqual(rt.d2h(d_sc_a, out_sc_bytes), ref_ps)
                    self.assertEqual(rt.d2h(d_out_tok, 4), ref_tok)
                    self.assertEqual(rt.d2h(d_state, 20), ref_st)
                    self.assertEqual(rt.d2h(d_ring, max_steps * 4), ref_ring)
                    exp_ring = tuple(((seed ^ (i * 0x9E3779B9) ^ 17) & 0xFFFFFFFF) for i in range(max_steps))
                    self.assertEqual(struct.unpack(f"<{max_steps}I", ref_ring), exp_ring)

                    # Prefill update_graph A -> B swap
                    st_pf = cg_ffi.CgStepDesc(
                        n_tokens=4, seq_len=seq_len, hidden_size=hidden, intermediate_size=hidden,
                        n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim, batch_size=1, split_kv=1, split_k=1,
                        eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim), mix_scale=1.0,
                        neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / head_dim,
                    )
                    rt.memset_zero(d_pong_a, out_q_bytes * 4)
                    rt.memset_zero(d_sc_a, out_sc_bytes * 4)
                    rt.exec_prefill(w, kv, sc_a, st_pf)
                    rt.sync()
                    pf_ref_q, pf_ref_sc = rt.d2h(d_pong_a, out_q_bytes * 4), rt.d2h(d_sc_a, out_sc_bytes * 4)
                    self.assertNotEqual(pf_ref_q, bytes(out_q_bytes * 4))

                    rt.memset_zero(d_pong_a, out_q_bytes * 4)
                    rt.memset_zero(d_sc_a, out_sc_bytes * 4)
                    pf_gexec = rt.exec_prefill_capture_graph(w, kv, sc_a, st_pf, stream)
                    rt.memset_zero(d_pong_b, out_q_bytes * 4)
                    rt.memset_zero(d_sc_b, out_sc_bytes * 4)
                    rc, reinst = rt.exec_prefill_update_graph(pf_gexec, w, kv, sc_b, st_pf, stream)
                    self.assertEqual(rc, 0)
                    self.assertFalse(reinst)
                    rt.graph_launch(pf_gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_pong_b, out_q_bytes * 4), pf_ref_q)
                    self.assertEqual(rt.d2h(d_sc_b, out_sc_bytes * 4), pf_ref_sc)
                    self.assertEqual(rt.d2h(d_pong_a, out_q_bytes * 4), bytes(out_q_bytes * 4))
                finally:
                    if pf_gexec:
                        rt.graph_destroy(pf_gexec)
                    if while_gexec:
                        rt.graph_destroy(while_gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

            # B. llm_speculative L1: cg_exec_spec_step (+capture/+update)
            sp_dir = root / "spec_l1"
            emit_multirung_bundle(
                out_dir=sp_dir, rungs="r2b_ada", profile="llm_speculative",
                fusion_level="L1", variants="1", verify=False, emit_py_demo=True,
            )
            sp_br = build_bundle(sp_dir, rungs="r2b_ada")
            self.assertTrue(sp_br["passed"], sp_br.get("failures"))
            sp_ffi = _load_bundle_module(sp_dir, "cg_ffi.py", "cg_ffi_e33_spec")
            with sp_ffi.CgRuntime(sp_br["runtime_so"], sp_dir, device_id=0) as rt:
                stream = rt.stream_create()
                allocs = []
                gexec = 0
                try:
                    def _sa(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    d_draft, d_target = _sa(64), _sa(64)
                    rt.h2d(d_draft, struct.pack("<4i", 11, 22, 33, 44))
                    rt.h2d(d_target, struct.pack("<4i", 11, 22, 99, 44))

                    def _set() -> dict[str, int]:
                        return {
                            k: _sa(64 if k == "out" else 16)
                            for k in ("out", "m", "kv_pos", "gdn_rb", "gdn_rbs", "upd_ckv", "fault", "idx_pos", "idx_rb", "eos", "b_in", "tree_m", "n_acc", "n_emit")
                        }

                    sa, sb = _set(), _set()

                    def _rst(s: dict[str, int], base: int) -> None:
                        for k, p in s.items():
                            rt.memset_zero(p, 64 if k == "out" else 16)
                        rt.h2d(s["kv_pos"], struct.pack("<i", base))
                        rt.sync()

                    def _desc(s: dict[str, int]):
                        return sp_ffi.CgSpecExecDesc(
                            draft_token_ids=d_draft, target_token_ids=d_target,
                            out_token_ids=s["out"], d_m_ptr=s["m"], d_kv_pos=s["kv_pos"],
                            d_gdn_rollback=s["gdn_rb"], d_gdn_rollback_steps=s["gdn_rbs"],
                            d_update_coarse_kv=s["upd_ckv"], d_fault_code=s["fault"],
                            d_indexer_rollback_pos=s["idx_pos"], d_indexer_do_rollback=s["idx_rb"],
                            d_eos_seen=s["eos"], d_b_in=s["b_in"], d_tree_m=s["tree_m"],
                            d_n_accepted=s["n_acc"], d_n_emitted=s["n_emit"],
                            m_verify=4, vocab_size=128, eos_token_id=2, swa_win=16, swa_cap=64,
                        )

                    da, db = _desc(sa), _desc(sb)
                    _rst(sa, 10)
                    rt.exec_spec_step(da, stream)
                    rt.sync(stream)
                    self.assertEqual(struct.unpack("<3i", rt.d2h(sa["out"], 12)), (11, 22, 99))
                    self.assertEqual(struct.unpack("<i", rt.d2h(sa["n_acc"], 4))[0], 2)
                    self.assertEqual(struct.unpack("<i", rt.d2h(sa["kv_pos"], 4))[0], 13)

                    _rst(sa, 10)
                    gexec = rt.exec_spec_step_capture_graph(da, stream)
                    _rst(sa, 10)
                    _rst(sb, 25)
                    rc, reinst = rt.exec_spec_step_update_graph(gexec, db, stream)
                    self.assertEqual(rc, 0)
                    self.assertFalse(reinst)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(struct.unpack("<3i", rt.d2h(sb["out"], 12)), (11, 22, 99))
                    self.assertEqual(struct.unpack("<i", rt.d2h(sb["n_emit"], 4))[0], 3)
                    self.assertEqual(struct.unpack("<i", rt.d2h(sb["kv_pos"], 4))[0], 28)
                    self.assertEqual(rt.d2h(sa["out"], 12), bytes(12))
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

    def test_04_live_fp64_parity_verify_nvfp4_and_fp8_c11_guard(self) -> None:
        """Live RTX 4060 Ti FP64 cosine parity (cos >= 0.999) + FP8 CG_PIPE_NORM_IS_FP8 guard proof."""
        nvcc, _sm_count = self._require_live_sm89()
        with tempfile.TemporaryDirectory(prefix="cg_r5_e33_par_") as td:
            root = Path(td)
            cases = (
                (
                    "attn_verify_i8",
                    {
                        "op": "attn_verify", "quant": "k5v5_paged_verify", "sm": "sm_89",
                        "head_dim": 128, "kv_pack": "paged_4k", "page_tokens": 32,
                        "scale_fmt": "ue8m7", "io_dtype": "i8_ue8m7", "split_kv": "off",
                    },
                ),
                (
                    "gemv_nvfp4_i8",
                    {
                        "op": "gemv", "quant": "nvfp4", "sm": "sm_89",
                        "io_dtype": "i8_ue8m7", "n_dim": 256, "k_dim": 512,
                    },
                ),
            )
            for tag, kwargs in cases:
                with self.subTest(kernel=tag):
                    cu_p = root / f"{tag}.cu"
                    bench_p = root / f"{tag}_bench.cu"
                    exe_p = root / f"{tag}_bench"
                    man = run_codegen(out_path=cu_p, emit_bench_path=bench_p, verify=True, **kwargs)
                    self.assertTrue(man.get("passed"), f"{tag} verify failed: {man}")
                    cc = subprocess.run(
                        [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(bench_p), "-o", str(exe_p)],
                        capture_output=True, text=True, check=False, timeout=120,
                    )
                    self.assertEqual(cc.returncode, 0, f"nvcc failed ({tag}):\n{cc.stderr}")
                    run_ok = subprocess.run([str(exe_p)], capture_output=True, text=True, check=False, timeout=60)
                    self.assertEqual(run_ok.returncode, 0, f"{tag} parity failed:\n{run_ok.stdout}\n{run_ok.stderr}")
                    self.assertIn("PARITY: PASS", run_ok.stdout)
                    m_cos = re.search(r"cos=([0-9.]+)", run_ok.stdout)
                    self.assertIsNotNone(m_cos, run_ok.stdout)
                    self.assertGreaterEqual(float(m_cos.group(1)), 0.999, run_ok.stdout)
                    run_pf = subprocess.run([str(exe_p), "--plant-fault"], capture_output=True, text=True, check=False, timeout=60)
                    self.assertEqual(run_pf.returncode, 2, f"{tag} --plant-fault rc={run_pf.returncode}")

            # FP8 C11 fail-closed guard proof
            fp8_dir = root / "dense_fp8"
            emit_multirung_bundle(
                out_dir=fp8_dir, rungs="r2b_ada", profile="llm_dense",
                fusion_level="L1", model_traits="weight_quant=fp8_e4m3_b128",
                variants="1", verify=False,
            )
            exec_c = (fp8_dir / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
            self.assertIn("#define CG_PIPE_NORM_IS_FP8 1", exec_c)
            self.assertIn("#define CG_PIPE_PROJ_DECODE_NEEDS_F32 1", exec_c)
            fp8_br = build_bundle(fp8_dir, rungs="r2b_ada")
            self.assertTrue(fp8_br["passed"], fp8_br.get("failures"))
            nm = subprocess.run(["nm", str(fp8_br["runtime_so"])], capture_output=True, text=True, check=True, timeout=30)
            self.assertNotIn("cg_pipe_run_proj_s4", nm.stdout, "FP8 runtime must not compile cg_pipe_run_proj_s4")


if __name__ == "__main__":
    unittest.main()
