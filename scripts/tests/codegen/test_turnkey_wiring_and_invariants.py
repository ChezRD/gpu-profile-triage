"""Contract-first tests for turnkey codegen wiring, primitives, ISA parity, and pipeline invariants."""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

SKILL_DIR = pathlib.Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle import plan_fusion_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_tool_parts.primitives import expand_prim_deps  # noqa: E402
from gpu_diag_lib.config_loader import (  # noqa: E402
    load_kernel_wiring_cfg,
    load_rungs_cfg,
    resolve_prim_tag,
)


class TurnkeyWiringAndInvariantsTests(unittest.TestCase):
    def test_01_prim_deps_transitive_and_zero_orphan_sections(self) -> None:
        # Contract: every inter-prim call in arch_primitives.cuh is declared in [prim_deps],
        # expand_prim_deps resolves multi-hop transitive deps & @variant refs, and 0 orphan @sections exist.
        kw = load_kernel_wiring_cfg()
        prim_txt = (SKILL_DIR / "templates" / "backends" / "cuda" / "arch_primitives.cuh").read_text(encoding="utf-8")
        prim_blocks: dict[str, str] = {}
        cur, buf = None, []
        for line in prim_txt.splitlines():
            m1 = re.match(r"\s*//\s*@prim:begin\s+(\S+)", line)
            m2 = re.match(r"\s*//\s*@prim:end\s+(\S+)", line)
            if m1:
                cur, buf = m1.group(1), []
            elif m2 and cur == m2.group(1):
                prim_blocks[cur] = "\n".join(buf)
                cur = None
            elif cur is not None:
                buf.append(line)

        fn_to_prims: dict[str, set[str]] = {}
        for tag, body in prim_blocks.items():
            for fn in re.findall(r"__device__\s+(?:__forceinline__\s+)?(?:static\s+)?[\w:<>*&\s]+\s+(\w+)\s*\(", body):
                fn_to_prims.setdefault(fn, set()).add(tag)

        deps = kw.get("prim_deps") or {}
        missing_edges: list[str] = []
        for tag, body in sorted(prim_blocks.items()):
            code_only = re.sub(r"/\*.*?\*/", "", body, flags=re.DOTALL)
            code_only = re.sub(r"//.*", "", code_only)
            own_fns = {fn for fn, tags in fn_to_prims.items() if tag in tags}
            declared_resolved: set[str] = set()
            for d in deps.get(tag) or ():
                ds = str(d)
                if ds.startswith("@"):
                    v = (kw.get("prim_variants") or {}).get(ds[1:]) or {}
                    if v.get("hi"):
                        declared_resolved.add(str(v["hi"]))
                    if v.get("lo"):
                        declared_resolved.add(str(v["lo"]))
                else:
                    declared_resolved.add(ds)
            for fn, tags in fn_to_prims.items():
                if fn in own_fns:
                    continue
                if re.search(r"\b" + re.escape(fn) + r"\s*\(", code_only) and not (tags & declared_resolved):
                    missing_edges.append(f"{tag} -> {fn} ({sorted(tags)})")
        self.assertEqual(missing_edges, [], f"Undeclared inter-primitive deps: {missing_edges}")

        # Transitive 2-hop resolution with SM-gated @ef_u32 variant:
        # load_u16_pad4_stream -> load_u32_pad4_stream -> @ef_u32
        exp_sm89 = expand_prim_deps(["load_u16_pad4_stream"], sm_num=89)
        self.assertEqual(
            exp_sm89,
            ["ldg_ef_u32_sm80", "load_u32_pad4_stream", "load_u16_pad4_stream"],
        )
        exp_sm61 = expand_prim_deps(["load_u16_pad4_stream"], sm_num=61)
        self.assertEqual(
            exp_sm61,
            ["ldg_ef_u32_legacy", "load_u32_pad4_stream", "load_u16_pad4_stream"],
        )
        # Single-hop deps still work when sm_num is omitted
        self.assertEqual(expand_prim_deps(["ldmatrix_x4_pp"]), ["ldmatrix_x4_sm75", "ldmatrix_x4_pp"])
        self.assertEqual(expand_prim_deps(["rope_rot_cw_helper"]), ["rope_fp64_horner", "rope_rot_cw_helper"])
        self.assertEqual(expand_prim_deps(["quant_s8_sum_cvt_helper"]), ["quant_s8_cvt_helper", "quant_s8_sum_cvt_helper"])

        # Zero orphan @section blocks across templates/backends/cuda/skel_*.cuh
        kw_txt = (SKILL_DIR / "config" / "cuda" / "kernel_wiring.toml").read_text(encoding="utf-8")
        codegen_py_files = sorted((SKILL_DIR / "scripts" / "gpu_diag_lib").rglob("codegen*.py"))
        codegen_py_files.append(SKILL_DIR / "scripts" / "gpu_diag_lib" / "codegen_tool_parts" / "sections.py")
        codegen_py_texts = {p: p.read_text(encoding="utf-8") for p in dict.fromkeys(codegen_py_files) if p.is_file()}
        all_codegen_py = "\n".join(codegen_py_texts.values())
        whole_file_inlined_cuhs = {
            m.group(1)
            for p, txt in codegen_py_texts.items()
            if p.parent.name == "gpu_diag_lib"
            and p.name not in ("codegen_tool.py", "codegen_multirung.py")
            and "read_text" in txt
            for m in re.finditer(r'["\'](skel_[a-z0-9_]+\.cuh)["\']', txt)
        }
        kw_sec_names = set(re.findall(r'"([a-z0-9_]+)"', kw_txt))
        dyn_prefixes = [str(v[1]) for v in (kw.get("dynamic_section_prefixes") or {}).values()]
        orphans: list[str] = []
        for cuh in sorted((SKILL_DIR / "templates" / "backends" / "cuda").glob("skel_*.cuh")):
            if cuh.name in whole_file_inlined_cuhs:
                continue
            for s in re.findall(r"//\s*@section:begin\s+(\S+)", cuh.read_text(encoding="utf-8")):
                if s in kw_sec_names or any(s.startswith(p) for p in dyn_prefixes):
                    continue
                if re.search(r'["\']' + re.escape(s) + r'["\']', all_codegen_py):
                    continue
                orphans.append(f"{cuh.name}::{s}")
        self.assertEqual(orphans, [], f"Orphan CUDA @section blocks: {orphans}")

        # Sanity: resolve_prim_tag keeps working for @ef_u32
        self.assertEqual(resolve_prim_tag("@ef_u32", 89, kw), "ldg_ef_u32_sm80")

    def test_02_isa_bitmask_ssot_parity_rungs_toml_vs_c_header(self) -> None:
        # Contract: config/cuda/rungs.toml supported_isa_features == cg_bundle_api.h cg_derive_isa_op_mask_common
        # across all 9 rungs (bits 0..15), verified by compiling real C11 code against cg_bundle_api.h.
        rungs_cfg = load_rungs_cfg()
        bits = rungs_cfg["isa_feature_bits"]
        inv_bits = {int(v): str(k) for k, v in bits.items()}
        hdr_dir = SKILL_DIR / "templates" / "common" / "runtime"

        with tempfile.TemporaryDirectory(prefix="isa_parity_") as td:
            c_src = pathlib.Path(td) / "chk_isa.c"
            exe = pathlib.Path(td) / "chk_isa"
            c_src.write_text(
                '#include <stdio.h>\n'
                '#include <stdlib.h>\n'
                '#include "cg_bundle_api.h"\n'
                'int main(int argc, char** argv) {\n'
                '  for (int i = 1; i < argc; ++i) {\n'
                '    int sm = atoi(argv[i]);\n'
                '    int has_tc = (sm >= 70) ? 1 : 0;\n'
                '    uint32_t m = cg_derive_isa_op_mask_common(sm, 0, has_tc, NULL, NULL) & 0xFFFFu;\n'
                '    printf("%d:%u\\n", sm, m);\n'
                '  }\n'
                '  return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            res_cc = subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{hdr_dir}", str(c_src), "-o", str(exe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_cc.returncode, 0, f"C11 compile failed: {res_cc.stderr}")
            sm_args = [str(rungs_cfg["rungs"][r]["sm_num"]) for r in rungs_cfg["rung_order"]]
            res_run = subprocess.run([str(exe), *sm_args], capture_output=True, text=True, check=True)
            c_masks = {int(k): int(v) for k, v in (ln.split(":") for ln in res_run.stdout.strip().splitlines())}

        drifts: list[str] = []
        for r in rungs_cfg["rung_order"]:
            sp = rungs_cfg["rungs"][r]
            sm_num = int(sp["sm_num"])
            toml_mask = sum(1 << int(bits[f]) for f in sp["supported_isa_features"])
            hdr_mask = c_masks[sm_num]
            if toml_mask != hdr_mask:
                only_t = [inv_bits[b] for b in range(16) if (toml_mask & (1 << b)) and not (hdr_mask & (1 << b))]
                only_c = [inv_bits[b] for b in range(16) if (hdr_mask & (1 << b)) and not (toml_mask & (1 << b))]
                drifts.append(f"{r}(sm_{sm_num}): toml_only={only_t} c_hdr_only={only_c}")
        self.assertEqual(drifts, [], f"ISA bitmask drift between rungs.toml and cg_bundle_api.h: {drifts}")

    def test_03_per_rung_profile_completeness_and_train_full_sm80_gate(self) -> None:
        # Contract: train_full requires sm_80+ (Ozaki-2/3 + FlashAttn-2 bwd), so sm<80 fails cleanly in
        # plan_fusion_bundle and is skipped under --rungs all; verify_bundle enforces profile requirements per rung.
        for low_rung in ("r0_dp4a", "r0b_volta", "r1_turing"):
            with self.assertRaises(ValueError, msg=f"train_full must reject {low_rung}"):
                plan_fusion_bundle(rung=low_rung, profile="train_full", fusion_level="L1")

        with tempfile.TemporaryDirectory(prefix="per_rung_prof_") as td:
            od = pathlib.Path(td) / "train_all"
            m = emit_multirung_bundle(
                out_dir=od, rungs="all", profile="train_full", fusion_level="L1",
                verify=False, deep_verify=False, variants="1",
            )
            self.assertEqual([s["rung"] for s in m["skipped_rungs"]], ["r0_dp4a", "r0b_volta", "r1_turing"])
            self.assertEqual(len(m["emitted_rungs"]), 6)
            vr_ok = verify_bundle(od, strict=False, profile="train_full")
            self.assertTrue(vr_ok["passed"], vr_ok.get("failures"))

            # Adversarial tamper: delete `train_flash_attn_bwd` from ONLY ONE rung's role_tables while keeping it
            # in other rungs and in global roles_spec -> per-rung profile check MUST fail closed!
            man_p = od / "bundle_manifest.json"
            man = json.loads(man_p.read_text(encoding="utf-8"))
            target_r = man["emitted_rungs"][0]
            man["rungs"][target_r]["role_tables"].pop("train_flash_attn_bwd", None)
            man_p.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
            vr_bad = verify_bundle(od, strict=False, profile="train_full")
            self.assertFalse(vr_bad["passed"], "Per-rung profile check failed to catch missing capability in one rung")
            self.assertTrue(
                any("BUNDLE_PROFILE_MISSING_CAPABILITY" in str(f) and target_r in str(f) for f in vr_bad["failures"]),
                f"Expected per-rung BUNDLE_PROFILE_MISSING_CAPABILITY mentioning {target_r}, got: {vr_bad['failures']}",
            )

    def test_04_c11_runtime_builds_on_autonomous_ring_and_single_op(self) -> None:
        # Contract: pure-C11 libcg_runtime builds cleanly with -Wall -Wextra -Werror even on bundles
        # without attention roles (`autonomous_ring` and single-op `--op repack`).
        with tempfile.TemporaryDirectory(prefix="c11_rt_build_") as td:
            for tag, kw in (
                ("ring", {"profile": "autonomous_ring", "rungs": "r2b_ada"}),
                ("repack", {"op": "repack", "quant": "flat_k16b", "rungs": "r2b_ada"}),
            ):
                od = pathlib.Path(td) / tag
                bld = pathlib.Path(td) / f"{tag}_bld"
                emit_multirung_bundle(
                    out_dir=od, verify=False, deep_verify=False, variants="1", **kw,
                )
                c1 = subprocess.run(
                    ["cmake", "-S", str(od), "-B", str(bld), "-DCG_BUILD_CUDA_TARGETS=OFF", "-Wno-author"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(c1.returncode, 0, f"[{tag}] cmake configure failed: {c1.stderr}")
                c2 = subprocess.run(
                    ["cmake", "--build", str(bld), "--target", "cg_runtime", "cg_runtime_static"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(c2.returncode, 0, f"[{tag}] C11 build failed:\n{c2.stdout}\n{c2.stderr}")
                self.assertTrue((bld / "libcg_runtime.so").is_file())
                self.assertTrue((bld / "libcg_runtime.a").is_file())

    def test_05_rt_pick_rung_forbids_cross_gen_arch_a_and_cmake_ptx_default(self) -> None:
        # Contract: sm_90a/100a/120a cubins are NOT forward-compatible across SM major generations;
        # cg_runtime_pick_rung_for_profile MUST fall back to generic sm_89/sm_86/sm_61 instead of sm_90a/100a.
        # Also CMakeLists.txt defaults CG_FATBIN_WITH_PTX to ON for minor-SM forward compatibility.
        with tempfile.TemporaryDirectory(prefix="pick_rung_") as td:
            od = pathlib.Path(td) / "b_no_r5"
            emit_multirung_bundle(
                out_dir=od, rungs="r0_dp4a,r2b_ada,r3_hopper,r4_bw_dc", profile="autonomous_ring",
                verify=False, deep_verify=False, variants="1",
            )
            cm_txt = (od / "CMakeLists.txt").read_text(encoding="utf-8")
            self.assertIn(
                'option(CG_FATBIN_WITH_PTX "Emit .fatbin with embedded compute_<sm> PTX alongside cubin for forward compatibility" ON)',
                cm_txt,
            )
            # Compile C11 probe against generated common/cg_runtime_loader.c
            probe_c = pathlib.Path(td) / "probe_pick.c"
            probe_exe = pathlib.Path(td) / "probe_pick"
            probe_c.write_text(
                '#include <stdio.h>\n'
                '#include <string.h>\n'
                '#include "cg_runtime_loader.h"\n'
                'static void chk(int maj, int mn, int tc) {\n'
                '  CgLiveGpuProfile p; memset(&p, 0, sizeof(p));\n'
                '  p.sm_major = maj; p.sm_minor = mn; p.has_live_tensor_cores = tc;\n'
                '  const char* r = cg_runtime_pick_rung_for_profile(&p);\n'
                '  printf("%d.%d:%d=%s\\n", maj, mn, tc, r ? r : "NULL");\n'
                '}\n'
                'int main(void) {\n'
                '  chk(6, 1, 0); chk(7, 5, 0); chk(8, 9, 1); chk(9, 0, 1); chk(10, 0, 1); chk(10, 3, 1); chk(12, 0, 1);\n'
                '  return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            res_cc = subprocess.run(
                [
                    "cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    f"-I{od / 'common'}", str(probe_c), str(od / "common" / "cg_runtime_loader.c"),
                    "-ldl", "-o", str(probe_exe),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_cc.returncode, 0, f"probe compile failed: {res_cc.stderr}")
            out = subprocess.run([str(probe_exe)], capture_output=True, text=True, check=True).stdout.strip().splitlines()
            got = dict(ln.split("=") for ln in out)
            self.assertEqual(got["6.1:0"], "r0_dp4a")
            self.assertEqual(got["7.5:0"], "r0_dp4a")
            self.assertEqual(got["8.9:1"], "r2b_ada")
            self.assertEqual(got["9.0:1"], "r3_hopper")
            self.assertEqual(got["10.0:1"], "r4_bw_dc")
            self.assertEqual(got["10.3:1"], "r4_bw_dc")
            # Critical: sm_120 without r5_bw_rtx MUST NOT pick sm_100a (r4_bw_dc) or sm_90a (r3_hopper)!
            self.assertEqual(got["12.0:1"], "r2b_ada")

    def test_06_turnkey_bundle_build_multirung_legacy_host_and_modern(self) -> None:
        # Contract: `gpu_diag.py bundle-build` compiles libcg_runtime.{so,a} AND .fatbin binaries across
        # legacy (sm_61 via Docker 12.4) + host (sm_89) + modern (sm_90a), and passes `bundle-verify --check-fatbins`.
        with tempfile.TemporaryDirectory(prefix="bundle_build_") as td:
            od = pathlib.Path(td) / "ring_multi"
            emit_multirung_bundle(
                out_dir=od, rungs="r0_dp4a,r2b_ada,r3_hopper", profile="autonomous_ring",
                verify=False, deep_verify=False, variants="1",
            )
            rep_p = pathlib.Path(td) / "build_rep.json"
            res = subprocess.run(
                [
                    sys.executable, str(SCRIPTS_DIR / "gpu_diag.py"),
                    "bundle-build", str(od), "--rungs", "all", "--json-out", str(rep_p),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, f"bundle-build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"], rep)
            self.assertTrue((od / "build_runtime" / "libcg_runtime.so").is_file())
            for r in ("r0_dp4a", "r2b_ada", "r3_hopper"):
                fbs = list((od / "rungs" / r).glob("*.fatbin"))
                self.assertTrue(len(fbs) >= 3, f"Expected >=3 fatbins for {r}, got {fbs}")
            vr = verify_bundle(od, strict=False, check_fatbins=True, profile="autonomous_ring")
            self.assertTrue(vr["passed"], vr.get("failures"))

    def test_07_embed_io_dtype_and_norm_qk_rope_across_profiles(self) -> None:
        # Contract: embed_lookup inherits resid io_dtype (`uint32_t*` for i8_ue8m7), all non-MLA
        # attention-bearing profiles emit norm_qk_rope_kv, and sm<80 prefill uses attn_prefill_dp4a.
        with tempfile.TemporaryDirectory(prefix="pipe_roles_") as td:
            od_dense = pathlib.Path(td) / "dense"
            m_d = emit_multirung_bundle(
                out_dir=od_dense, rungs="r0_dp4a,r2b_ada", profile="llm_dense",
                fusion_level="L1", verify=False, deep_verify=False, variants="1",
            )
            emb_params = {p["name"]: p["c_type"] for p in m_d["roles_spec"]["embed_lookup"]["c_abi_params"]}
            self.assertIn("uint32_t", emb_params["y_out"], f"embed_lookup y_out must match i8_ue8m7 resid, got {emb_params}")

            exec_c = (od_dense / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
            self.assertIn("#define CG_PIPE_HAS_ATTN_PREFILL_DP4A 1", exec_c)
            self.assertIn("#define CG_PIPE_HAS_PROJ_DECODE 1", exec_c)
            self.assertNotIn("return (CG_PIPE_HAS_PROJ || CG_PIPE_HAS_PROJ_S8) ? 0 : -1;", exec_c)

            for prof in ("llm_speculative", "llm_hybrid_gdn", "llm_moe", "vlm"):
                od_p = pathlib.Path(td) / prof
                m_p = emit_multirung_bundle(
                    out_dir=od_p, rungs="r2b_ada", profile=prof,
                    fusion_level="L1", verify=False, deep_verify=False, variants="1",
                )
                self.assertIn("norm_qk_rope_kv", m_p["roles_spec"], f"{prof} missing norm_qk_rope_kv")
                vr = verify_bundle(od_p, strict=False, profile=prof)
                self.assertTrue(vr["passed"], f"{prof} failed verify_bundle: {vr.get('failures')}")

    def test_08_layer_exec_real_weights_gpu_fp64_parity_and_fail_closed(self) -> None:
        # Contract: cg_exec_layer_decode & cg_exec_layer_prefill compute true
        # h_mid = mix * (W_o @ o_in) + h_in and h_out = mix * (W_down @ down_in) + h_mid
        # with real non-zero int4_g128 weights, and fail closed if o_in_q / down_in_q is omitted.
        import math
        import struct

        from gpu_diag_lib.codegen_bundle_build import build_bundle

        with tempfile.TemporaryDirectory(prefix="real_weights_") as td:
            td_p = pathlib.Path(td)
            od = td_p / "dense"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", fusion_level="L1",
                verify=False, deep_verify=False, variants="1", emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            sys.path.insert(0, str(od / "bindings" / "python"))
            try:
                import importlib

                import cg_ffi as cg_ffi_mod
                cg_ffi_mod = importlib.reload(cg_ffi_mod)
            finally:
                sys.path.pop(0)

            self.assertTrue(hasattr(cg_ffi_mod.CgLayerScratch, "o_in_q"), "CgLayerScratch missing o_in_q")
            self.assertTrue(hasattr(cg_ffi_mod.CgLayerScratch, "down_in_q"), "CgLayerScratch missing down_in_q")
            self.assertTrue(hasattr(cg_ffi_mod.CgLayerWeights, "w_ffn"), "CgLayerWeights missing w_ffn")
            self.assertTrue(hasattr(cg_ffi_mod.CgWeightDesc, "keeper_w_ptr"), "CgWeightDesc missing keeper_w_ptr")
            self.assertFalse(hasattr(cg_ffi_mod.CgLayerWeights, "w_ffn_keep_u4"), "stale flat w_ffn_keep_u4 remained")

            # Construct exact int4_g128 matrix W_o (all +1 -> nib=9, scale=0.5 -> real w=+0.5)
            # and W_down (all +2 -> nib=10, scale=0.25 -> real w=+0.5) over H=256, M=4.
            m_tok, h_dim, n_q, n_kv, hd = 4, 256, 2, 2, 128
            n_grp = h_dim // 128
            # UE8M7(1.0) = 0x3F80; f16(0.5) = 0x3800; f16(0.25) = 0x3400; f16(1.0) = 0x3C00
            u16_one_ue8m7 = 0x3F80
            f16_half = 0x3800
            f16_qtr = 0x3400

            with cg_ffi_mod.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                allocs: list[int] = []
                def _a(nb: int) -> int:
                    p = rt.alloc(max(256, nb))
                    allocs.append(p)
                    return p
                try:
                    d_ping_q = _a(m_tok * h_dim)
                    d_ping_sc = _a(m_tok * n_grp * 2)
                    d_pong_q = _a(m_tok * h_dim)
                    d_pong_sc = _a(m_tok * n_grp * 2)
                    d_act_q = _a(m_tok * h_dim)
                    d_act_sc = _a(m_tok * 4)
                    d_o_in_q = _a(m_tok * h_dim)
                    d_o_in_sc = _a(m_tok * 4)
                    d_dn_in_q = _a(m_tok * h_dim)
                    d_dn_in_sc = _a(m_tok * 4)
                    d_q = _a(n_q * m_tok * hd)
                    d_k = _a(n_kv * m_tok * hd)
                    d_v = _a(n_kv * m_tok * hd)
                    d_qs_f = _a(n_q * 4)
                    d_ks_f = _a(n_kv * m_tok * 4)
                    d_vs_f = _a(n_kv * m_tok * 4)
                    d_qs_u = _a(n_q * m_tok * 2)
                    d_out_f = _a(n_q * m_tok * hd * 4)
                    d_gam = _a(h_dim * 4)
                    d_w_o = _a(h_dim * (h_dim // 2))
                    d_ws_o = _a(h_dim * n_grp * 2)
                    d_w_dn = _a(h_dim * (h_dim // 2))
                    d_ws_dn = _a(h_dim * n_grp * 2)
                    d_row_ones = _a(h_dim * 2)

                    # h_in = 1.0 everywhere (int8=1, ue8m7=1.0 -> real=1.0)
                    rt.h2d(d_ping_q, bytes([1] * (m_tok * h_dim)))
                    rt.h2d(d_ping_sc, struct.pack(f"<{m_tok * n_grp}H", *([u16_one_ue8m7] * (m_tok * n_grp))))
                    # o_in = 2 everywhere with scale_a = 0.01 -> dot per row = 256 * (0.5 * 0.02) = 2.56 -> h_mid = 1.0 + 2.56 = 3.56
                    rt.h2d(d_o_in_q, bytes([2] * (m_tok * h_dim)))
                    rt.h2d(d_o_in_sc, struct.pack(f"<{m_tok}f", *([0.01] * m_tok)))
                    # down_in = 3 everywhere with scale_a = 0.01 -> dot per row = 256 * (0.5 * 0.03) = 3.84 -> h_out = 3.56 + 3.84 = 7.40
                    rt.h2d(d_dn_in_q, bytes([3] * (m_tok * h_dim)))
                    rt.h2d(d_dn_in_sc, struct.pack(f"<{m_tok}f", *([0.01] * m_tok)))
                    # W_o nib=+1 -> unsigned 9 -> 0x99 packed; W_down nib=+2 -> unsigned 10 -> 0xAA packed
                    rt.h2d(d_w_o, bytes([0x99] * (h_dim * (h_dim // 2))))
                    rt.h2d(d_ws_o, struct.pack(f"<{h_dim * n_grp}H", *([f16_half] * (h_dim * n_grp))))
                    rt.h2d(d_w_dn, bytes([0xAA] * (h_dim * (h_dim // 2))))
                    rt.h2d(d_ws_dn, struct.pack(f"<{h_dim * n_grp}H", *([f16_qtr] * (h_dim * n_grp))))
                    rt.h2d(d_row_ones, struct.pack(f"<{h_dim}H", *([0x3C00] * h_dim)))
                    rt.h2d(d_gam, struct.pack(f"<{h_dim}f", *([1.0] * h_dim)))
                    rt.memset_zero(d_q, n_q * m_tok * hd)
                    rt.memset_zero(d_k, n_kv * m_tok * hd)
                    rt.memset_zero(d_v, n_kv * m_tok * hd)
                    rt.h2d(d_qs_f, struct.pack(f"<{n_q}f", *([0.01] * n_q)))
                    rt.h2d(d_ks_f, struct.pack(f"<{n_kv * m_tok}f", *([0.01] * (n_kv * m_tok))))
                    rt.h2d(d_vs_f, struct.pack(f"<{n_kv * m_tok}f", *([0.01] * (n_kv * m_tok))))
                    rt.h2d(d_qs_u, struct.pack(f"<{n_q * m_tok}H", *([u16_one_ue8m7] * (n_q * m_tok))))

                    kv = cg_ffi_mod.CgKvView(max_pages=1, page_tokens=32, rotary_dim=hd)
                    step = cg_ffi_mod.CgStepDesc(
                        n_tokens=m_tok, seq_len=m_tok, prefix_len=0,
                        hidden_size=h_dim, intermediate_size=h_dim,
                        n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1,
                        split_kv=1, split_k=1, eps=1e-6, inv_sqrt_d=1.0 / math.sqrt(hd), mix_scale=1.0,
                    )
                    w_real = cg_ffi_mod.CgLayerWeights(
                        norm_attn_gamma=d_gam,
                        w_o=cg_ffi_mod.CgWeightDesc(data_ptr=d_w_o, aux_ptr=d_ws_o, scales_ptr=d_row_ones),
                        norm_ffn_gamma=d_gam,
                        w_down=cg_ffi_mod.CgWeightDesc(data_ptr=d_w_dn, aux_ptr=d_ws_dn, scales_ptr=d_row_ones),
                    )
                    # Fail-closed check: missing o_in_q with w_o.data_ptr != 0 MUST raise RuntimeError
                    sc_bad = cg_ffi_mod.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=d_pong_q, pong_scales=d_pong_sc,
                        act_q=d_act_q, act_scale_f32=d_act_sc, q_q=d_q, k_in=d_k, v_in=d_v,
                        q_scales_f32=d_qs_f, k_scales_f32=d_ks_f, v_scales_f32=d_vs_f,
                        q_scales_ue8m7=d_qs_u, d_out_f32=d_out_f,
                    )
                    with self.assertRaises(RuntimeError):
                        rt.exec_prefill(w_real, kv, sc_bad, step)

                    # Full prefill layer with real weights -> final h_out lands in ping_q/ping_scales == 7.40
                    sc_ok = cg_ffi_mod.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=d_pong_q, pong_scales=d_pong_sc,
                        act_q=d_act_q, act_scale_f32=d_act_sc,
                        o_in_q=d_o_in_q, o_in_scale_f32=d_o_in_sc,
                        down_in_q=d_dn_in_q, down_in_scale_f32=d_dn_in_sc,
                        q_q=d_q, k_in=d_k, v_in=d_v,
                        q_scales_f32=d_qs_f, k_scales_f32=d_ks_f, v_scales_f32=d_vs_f,
                        q_scales_ue8m7=d_qs_u, d_out_f32=d_out_f,
                    )
                    rt.exec_prefill(w_real, kv, sc_ok, step)
                    rt.sync()
                    out_q = struct.unpack(f"<{m_tok * h_dim}b", rt.d2h(d_ping_q, m_tok * h_dim))
                    out_sc = struct.unpack(f"<{m_tok * n_grp}H", rt.d2h(d_ping_sc, m_tok * n_grp * 2))
                    # Decode UE8M7(bits) -> float32 via `(bits << 16)`
                    sc0 = struct.unpack("<f", struct.pack("<I", out_sc[0] << 16))[0]
                    got_val = out_q[0] * sc0
                    self.assertAlmostEqual(got_val, 7.40, delta=0.15, msg=f"Expected h_out~7.40, got {got_val} (q={out_q[0]}, sc={sc0})")
                finally:
                    for p in reversed(allocs):
                        rt.free(p)

    def test_09_turnkey_repack_profile_all_9_rungs_and_c11_build(self) -> None:
        # Contract: `--profile repack --rungs all` emits all 14 repack ops across all 9 rungs,
        # builds cleanly with bundle-build (C11 -Werror + multi-rung fatbins), and passes bundle-verify.
        from gpu_diag_lib.codegen_bundle_build import build_bundle

        with tempfile.TemporaryDirectory(prefix="repack_prof_") as td:
            od = pathlib.Path(td) / "repack_all"
            m = emit_multirung_bundle(
                out_dir=od, rungs="all", profile="repack", fusion_level="L1",
                verify=False, deep_verify=False, variants="1",
            )
            self.assertEqual(len(m["emitted_rungs"]), 9)
            self.assertEqual(len(m["roles_spec"]), 14)
            for exp_r in ("repack_flat_k16b", "repack_w8a8_g128", "repack_ozaki2_soa", "repack_k5v5_split", "repack_tile_page4k", "repack_q4_0_r8", "repack_planar_u4_p1", "repack_planar_scales_u16"):
                self.assertIn(exp_r, m["roles_spec"])
            pg = m.get("pipeline_graph") or {}
            self.assertEqual(len((pg.get("steps") or {}).get("repack") or []), 14)
            br = build_bundle(od, rungs="r0_dp4a,r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            vr = verify_bundle(od, strict=False, check_fatbins=True, target_rung="r2b_ada", profile="repack")
            self.assertTrue(vr["passed"], vr.get("failures"))

    def test_10_weight_quant_and_kv_codec_traits_e2e(self) -> None:
        # Contract: `--model-traits weight_quant=...,kv_codec=...` selects real GGUF/FP8/NVFP4/KV codecs
        # across proj_decode, proj, norm_qk_rope_kv, attn_decode, and attn_verify and passes bundle-verify.
        with tempfile.TemporaryDirectory(prefix="traits_wq_kv_") as td:
            od1 = pathlib.Path(td) / "q4k_k5v4"
            m1 = emit_multirung_bundle(
                out_dir=od1, rungs="r0_dp4a,r2b_ada", profile="llm_dense", fusion_level="L1",
                model_traits="weight_quant=q4_k,kv_codec=k5v4_kv",
                verify=False, deep_verify=False, variants="1",
            )
            self.assertEqual(m1["roles_spec"]["proj_decode"]["mode"], "q4_k")
            self.assertEqual(m1["roles_spec"]["proj"]["mode"], "q4_k")
            self.assertEqual(m1["roles_spec"]["norm_qk_rope_kv"]["kv_contract"]["codec_id"], "k5v4")
            self.assertEqual(m1["roles_spec"]["attn_decode"]["mode"], "k5v4_kv")
            self.assertEqual(m1["roles_spec"]["attn_verify"]["mode"], "k5v4_paged_verify")
            vr1 = verify_bundle(od1, strict=False, profile="llm_dense")
            self.assertTrue(vr1["passed"], vr1.get("failures"))

            od2 = pathlib.Path(td) / "nvfp4_peel"
            m2 = emit_multirung_bundle(
                out_dir=od2, rungs="r2b_ada", profile="llm_dense", fusion_level="L1",
                model_traits="weight_quant=nvfp4,kv_codec=k5v5_peel_hi4",
                verify=False, deep_verify=False, variants="1",
            )
            self.assertEqual(m2["roles_spec"]["proj_decode"]["mode"], "nvfp4")
            self.assertEqual(m2["roles_spec"]["proj"]["mode"], "nvfp4_k16")
            self.assertEqual(m2["roles_spec"]["proj_nvfp4_qmma"]["mode"], "nvfp4_qmma")
            self.assertEqual(m2["roles_spec"]["norm_qk_rope_kv"]["kv_contract"]["codec_id"], "k5v5")
            self.assertEqual(m2["roles_spec"]["attn_decode"]["mode"], "k5v5_peel_hi4")
            vr2 = verify_bundle(od2, strict=False, profile="llm_dense")
            self.assertTrue(vr2["passed"], vr2.get("failures"))

            od3 = pathlib.Path(td) / "fp8_e4m3"
            m3 = emit_multirung_bundle(
                out_dir=od3, rungs="r2b_ada", profile="llm_dense", fusion_level="L1",
                model_traits="weight_quant=fp8_e4m3_b128",
                verify=False, deep_verify=False, variants="1",
            )
            self.assertEqual(m3["roles_spec"]["proj"]["mode"], "fp8_e4m3_b128")
            vr3 = verify_bundle(od3, strict=False, profile="llm_dense")
            self.assertTrue(vr3["passed"], vr3.get("failures"))

    def test_11_nondense_training_ring_pipeline_graphs_and_c11_executors(self) -> None:
        # Contract: train_full, llm_moe, llm_hybrid_gdn, vlm, autonomous_ring all emit non-empty
        # domain steps & edges in pipeline_graph and compile C11 domain executors with -Wall -Wextra -Werror.
        cases = [
            ("train_full", "train", "cg_exec_train_step"),
            ("llm_moe", "moe", "cg_exec_layer_moe"),
            ("llm_hybrid_gdn", "recur", "cg_exec_layer_gdn"),
            ("vlm", "vision", "cg_exec_vision_block"),
            ("autonomous_ring", "ring", "cg_exec_layer_moe"),
        ]
        with tempfile.TemporaryDirectory(prefix="nondense_exec_") as td:
            for prof, step_key, c_fn in cases:
                od = pathlib.Path(td) / prof
                bld = pathlib.Path(td) / f"{prof}_bld"
                m = emit_multirung_bundle(
                    out_dir=od, rungs="r2b_ada", profile=prof, fusion_level="L1",
                    verify=False, deep_verify=False, variants="1",
                )
                pg = m.get("pipeline_graph") or {}
                self.assertTrue(len((pg.get("steps") or {}).get(step_key) or []) >= 2, f"{prof} missing steps[{step_key}]")
                self.assertTrue(
                    any(e.get("mode") == step_key for e in (pg.get("edges") or [])),
                    f"{prof} missing pipeline_graph edges for mode={step_key}: {pg.get('edges')}",
                )
                hdr = (od / "common" / "cg_pipeline_api.h").read_text(encoding="utf-8")
                self.assertIn(c_fn, hdr)
                c1 = subprocess.run(
                    ["cmake", "-S", str(od), "-B", str(bld), "-DCG_BUILD_CUDA_TARGETS=OFF", "-Wno-author"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(c1.returncode, 0, f"[{prof}] cmake cfg failed: {c1.stderr}")
                c2 = subprocess.run(
                    ["cmake", "--build", str(bld), "--target", "cg_runtime"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(c2.returncode, 0, f"[{prof}] C11 build failed:\n{c2.stdout}\n{c2.stderr}")


if __name__ == "__main__":
    unittest.main()
