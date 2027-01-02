"""Canonical naming, KV ladder, profile completeness, ring ABI, and attention/verify contracts (07..14)."""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .common import (
    BUNDLE_PROFILE_REQUIREMENTS,
    ENGINE_KERNEL_CONTRACT,
    GPU_DIAG,
    KV_CODEC_ORDER,
    KV_CODEC_REGISTRY,
    build_codegen_catalog,
    classify_kv_layer,
    classify_weight_hadamard,
    compute_paged_4k_geometry,
    emit_multirung_bundle,
    resolve_quant_alias,
    synthesize_policies,
    validate_kv_producer_math,
    verify_bundle,
)


class ContractsCoreMixin:
    def test_07_canonical_naming_zero_collisions_and_quant_aliases(self) -> None:
        """Distinct rungs (sm_70/sm_80), schedules (streamk vs splitk), and KV axes must produce unique names; aliases must resolve."""
        n61 = synthesize_policies(op="gemv", sm="sm_61", quant="q4_k")["kernel_name"]
        for old_sm in ("sm_50", "sm_52", "sm_60"):
            with self.assertRaises(ValueError, msg=f"{old_sm} must fail closed (< sm_61)") as ctx:
                synthesize_policies(op="gemv", sm=old_sm, quant="q4_k")
            self.assertIn("sm_61", str(ctx.exception))
        n70 = synthesize_policies(op="gemv", sm="sm_70", quant="q4_k")["kernel_name"]
        n80 = synthesize_policies(op="gemv", sm="sm_80", quant="q4_k")["kernel_name"]
        n86 = synthesize_policies(op="gemv", sm="sm_86", quant="q4_k")["kernel_name"]
        self.assertEqual(len({n61, n70, n80, n86}), 4, f"Rung naming collision: {(n61, n70, n80, n86)}")
        self.assertTrue(n70.startswith("k_r0b_"))
        self.assertTrue(n80.startswith("k_r2dc_"))

        n_sk = synthesize_policies(op="imma", rung="r2b_ada", quant="int8", split_k="4", m_dim=64, n_dim=4096, k_dim=4096)["kernel_name"]
        n_stk = synthesize_policies(op="imma", rung="r2b_ada", quant="int8", split_k="streamk", m_dim=256, n_dim=4096, k_dim=4096)["kernel_name"]
        n_dm = synthesize_policies(op="imma", rung="r2b_ada", quant="int8", d_m_ptr=True)["kernel_name"]
        self.assertNotEqual(n_sk, n_stk)
        self.assertTrue(n_stk.endswith("_streamk"))
        self.assertTrue(n_dm.endswith("_dm"))

        pre64 = synthesize_policies(op="attn_prefill", rung="r2b_ada", quant="flash_i8", head_dim=64)["kernel_name"]
        pre128 = synthesize_policies(op="attn_prefill", rung="r2b_ada", quant="flash_i8", head_dim=128)["kernel_name"]
        self.assertNotEqual(pre64, pre128)
        self.assertTrue(pre64.endswith("_d64"))

        kv_names = {
            synthesize_policies(op="attn_decode", rung="r2b_ada", quant="k5v5", head_dim=128)["kernel_name"],
            synthesize_policies(op="attn_decode", rung="r2b_ada", quant="k5v5", head_dim=256)["kernel_name"],
            synthesize_policies(op="attn_decode", rung="r2b_ada", quant="k5v5", head_dim=512)["kernel_name"],
            synthesize_policies(op="attn_decode", rung="r2b_ada", quant="k5v5", head_dim=128, scale_fmt="f16")["kernel_name"],
            synthesize_policies(op="attn_decode", rung="r2b_ada", quant="k5v5", head_dim=128, scale_fmt="e8m0")["kernel_name"],
            synthesize_policies(op="attn_decode", rung="r2b_ada", quant="k5v5", head_dim=128, fast_exp="cody_waite")["kernel_name"],
            synthesize_policies(op="attn_decode", rung="r2b_ada", quant="k5v5", head_dim=128, kv_pack="paged_4k")["kernel_name"],
        }
        self.assertEqual(len(kv_names), 7, f"KV specialization naming collision: {kv_names}")

        # Cross-op canonical aliases
        self.assertEqual(resolve_quant_alias("imma", "nvfp4", sm_num=89)[0], "nvfp4_qmma")
        self.assertEqual(resolve_quant_alias("imma", "nvfp4", sm_num=86)[0], "nvfp4_k16")
        self.assertEqual(resolve_quant_alias("imma", "int8_row", sm_num=89)[0], "int8")
        self.assertEqual(resolve_quant_alias("imma", "mxfp6_e2m3", sm_num=89)[0], "mxfp6_e2m3_planar")
        self.assertEqual(resolve_quant_alias("gemv", "nvfp4_qmma", sm_num=89)[0], "nvfp4")
        self.assertEqual(resolve_quant_alias("gemv", "mxfp6_e2m3_planar", sm_num=89)[0], "mxfp6_e2m3")
        self.assertEqual(resolve_quant_alias("attn_decode", "k5v5", sm_num=89)[0], "k5v5_kv")
        self.assertEqual(resolve_quant_alias("attn_decode", "k4v3", sm_num=89)[0], "k4v3_kv")
        self.assertEqual(resolve_quant_alias("attn_decode", "k4v2", sm_num=89)[0], "k4v2_kv")
        self.assertEqual(resolve_quant_alias("attn_verify", "k5v5", sm_num=89)[0], "k5v5_verify")

        # Live synthesize_policies accepts canonical aliases cleanly
        p_nv_ada = synthesize_policies(op="imma", rung="r2b_ada", quant="nvfp4")
        self.assertEqual(p_nv_ada["quant"], "nvfp4_qmma")
        self.assertEqual(p_nv_ada["codec_contracts"]["codec_id"], "nvfp4")
        p_nv_amp = synthesize_policies(op="imma", rung="r2_ampere", quant="nvfp4")
        self.assertEqual(p_nv_amp["quant"], "nvfp4_k16")
        p_kv = synthesize_policies(op="attn_decode", rung="r2b_ada", quant="k5v5")
        self.assertEqual(p_kv["quant"], "k5v5_kv")
        self.assertEqual(p_kv["codec_contracts"]["kv_contract"]["codec_id"], "k5v5")

    def test_08_kv_ladder_k4v2_to_q8_k5v5_invariants_and_hadamard_policies(self) -> None:
        """KV ladder must cover k4v2..q8 with k5v5 primary invariants; Hadamard policies must classify required/recommended/optional/none."""
        for cid in ("k4v2", "k4v3", "k4v4", "k5v5_peel_hi4", "k5v4", "k5v5", "q8"):
            self.assertIn(cid, KV_CODEC_ORDER)
            self.assertIn(cid, KV_CODEC_REGISTRY)

        k5v5 = KV_CODEC_REGISTRY["k5v5"]
        self.assertEqual(k5v5["tier"], "primary_champion")
        self.assertTrue(k5v5["split_plane"])
        self.assertTrue(k5v5["peelable"])
        self.assertTrue(k5v5["accuracy_invariants"]["hi4_lo1_split_plane"])
        self.assertTrue(k5v5["accuracy_invariants"]["runtime_peel_zero_repack"])
        self.assertTrue(k5v5["accuracy_invariants"]["k_mean_centering"])
        self.assertTrue(k5v5["accuracy_invariants"]["ue8m7_zero_subnormal_cliff"])
        self.assertTrue(k5v5["accuracy_invariants"]["v_min_bits_safe"])

        self.assertEqual(KV_CODEC_REGISTRY["k4v3"]["hadamard_policy"], "recommended")
        self.assertFalse(KV_CODEC_REGISTRY["k4v3"]["accuracy_invariants"]["v_min_bits_safe"])
        self.assertEqual(KV_CODEC_REGISTRY["k4v2"]["hadamard_policy"], "required")
        self.assertTrue(KV_CODEC_REGISTRY["k4v2"]["accuracy_invariants"]["refit_required"])

        # Hadamard policy classification across weight codecs
        for req_q in ("exl3_bytesum_4b", "trellis_4b", "fq4", "fitq_t2", "dict2d", "vq2d_dup8", "pq2_0", "trit5"):
            self.assertEqual(classify_weight_hadamard(req_q), ("required", "fwht128"), req_q)
        self.assertEqual(classify_weight_hadamard("w4a4"), ("recommended", "fwht128_s4"))
        for rec_q in ("nvfp4_qmma", "mxfp4", "int4_g128", "q2_k", "q3_k", "iq2_xs"):
            self.assertEqual(classify_weight_hadamard(rec_q), ("recommended", "fwht128"), rec_q)
        for opt_q in ("q4_k", "q4_0", "int8", "fp8_e4m3_b128"):
            self.assertEqual(classify_weight_hadamard(opt_q), ("optional", "fwht128"), opt_q)
        for none_q in ("bf16_pass", "sp_2to4_s8"):
            self.assertEqual(classify_weight_hadamard(none_q), ("none", "none"), none_q)

        cat = build_codegen_catalog()
        self.assertEqual(cat["codec_registry"]["kv_primary_default"], "k5v5")
        self.assertEqual(len(cat["codec_registry"]["kv_ladder"]), len(KV_CODEC_ORDER))

    def test_09_bundle_verify_enforces_hadamard_and_kv_producer_consumer_contracts(self) -> None:
        """bundle-verify must fail closed on missing Hadamard producer in multi-role bundles and mismatched KV producer/consumer."""
        with tempfile.TemporaryDirectory(prefix="cg_kv_fwht_gate_") as td:
            bdir = Path(td) / "base"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                op="gemv",
                quant="fq4",
                verify=False,
                deep_verify=False,
            )
            # Single-op fq4 bundle: passes non-strict with explicit EXTERNAL_HADAMARD_REQUIRED warning
            r_single = verify_bundle(bdir, strict=False)
            self.assertTrue(r_single["passed"], r_single["failures"])
            self.assertTrue(any("EXTERNAL_HADAMARD_REQUIRED" in w for w in r_single["warnings"]))

            base_man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))

            # 1. Multi-role bundle with norm_quant but NO FWHT producer -> BUNDLE_HADAMARD_PRODUCER_MISSING
            d_nofwht = Path(td) / "no_fwht"
            shutil.copytree(bdir, d_nofwht)
            m1 = copy.deepcopy(base_man)
            m1["roles_spec"]["norm_in"] = {
                "op": "norm_quant",
                "mode": "rmsnorm_quant",
                "abi_sha256": "0" * 64,
                "c_abi_params": [],
                "hadamard_producer": False,
                "hadamard_contract": {"policy": "none", "kind": "none", "axes": "none", "requires_external_hadamard": False},
            }
            (d_nofwht / "bundle_manifest.json").write_text(json.dumps(m1, indent=2), encoding="utf-8")
            r_nofwht = verify_bundle(d_nofwht, strict=False)
            self.assertFalse(r_nofwht["passed"])
            self.assertTrue(any("BUNDLE_HADAMARD_PRODUCER_MISSING" in f for f in r_nofwht["failures"]), r_nofwht["failures"])

            # Adding FWHT producer clears the gate
            m1["roles_spec"]["norm_in"]["mode"] = "rmsnorm_fwht_quant"
            m1["roles_spec"]["norm_in"]["hadamard_producer"] = True
            (d_nofwht / "bundle_manifest.json").write_text(json.dumps(m1, indent=2), encoding="utf-8")
            self.assertTrue(verify_bundle(d_nofwht, strict=False)["passed"])

            # 2. Mismatched KV producer (q8 planar D=128) vs consumer (k5v5 paged_4k D=256) -> BUNDLE_KV_CONTRACT_MISMATCH
            d_kv = Path(td) / "kv_mismatch"
            shutil.copytree(bdir, d_kv)
            m2 = copy.deepcopy(base_man)
            _p4k_params = [
                {"name": "block_tables", "c_type": "const int32_t*", "ptr_depth": 1, "kind": "i32"},
                {"name": "max_pages", "c_type": "int", "ptr_depth": 0, "kind": "i32"},
            ]
            m2["roles_spec"]["kv_prod"] = {
                "op": "norm_quant",
                "mode": "qknorm_rope_kvstore",
                "abi_sha256": "1" * 64,
                "c_abi_params": _p4k_params,
                "hadamard_producer": True,
                "kv_contract": {"role_kind": "producer", "codec_id": "q8", "kv_pack": "planar", "head_dim": 128},
            }
            m2["roles_spec"]["kv_cons"] = {
                "op": "attn_decode",
                "mode": "k5v5_kv",
                "abi_sha256": "2" * 64,
                "c_abi_params": _p4k_params,
                "kv_contract": {"role_kind": "consumer", "codec_id": "k5v5", "kv_pack": "paged_4k", "head_dim": 256},
            }
            (d_kv / "bundle_manifest.json").write_text(json.dumps(m2, indent=2), encoding="utf-8")
            r_kv = verify_bundle(d_kv, strict=False)
            self.assertFalse(r_kv["passed"])
            kv_errs = [f for f in r_kv["failures"] if "BUNDLE_KV_CONTRACT_MISMATCH" in f]
            self.assertEqual(len(kv_errs), 3, f"Expected 3 KV mismatches (codec, pack, head_dim), got: {kv_errs}")

            # 3. Compatible k5v5 producer + k5v5_peel_hi4 runtime-trim consumer -> PASS
            m2["roles_spec"]["kv_prod"]["kv_contract"] = {
                "role_kind": "producer", "codec_id": "k5v5", "kv_pack": "paged_4k", "head_dim": 128,
            }
            m2["roles_spec"]["kv_cons"]["kv_contract"] = {
                "role_kind": "consumer", "codec_id": "k5v5_peel_hi4", "parent_storage": "k5v5", "kv_pack": "paged_4k", "head_dim": 128,
            }
            (d_kv / "bundle_manifest.json").write_text(json.dumps(m2, indent=2), encoding="utf-8")
            r_peel = verify_bundle(d_kv, strict=False)
            self.assertTrue(r_peel["passed"], f"Zero-repack k5v5_peel_hi4 over k5v5 must pass: {r_peel['failures']}")

    def test_10_engine_kernel_contract_and_profile_completeness_gate(self) -> None:
        """`ENGINE_KERNEL_CONTRACT` domain capabilities must surface in `--catalog` and enforce fail-closed `--profile` checks."""
        caps = [t["capability"] for t in ENGINE_KERNEL_CONTRACT]
        self.assertEqual(len(caps), 12)
        self.assertEqual(len(set(caps)), 12)
        self.assertIn("kv_producer_full_ladder", caps)
        self.assertIn("attn_varlen_paged_and_verify_parity", caps)
        self.assertIn("autonomous_vram_ring_and_detached_graph", caps)
        self.assertIn("frontier_llm_inference_patterns", caps)
        self.assertIn("diffusion_lm_block_unmask", caps)
        self.assertTrue(all("task_id" not in t for t in ENGINE_KERNEL_CONTRACT))
        cat = build_codegen_catalog()
        ec = cat["engine_kernel_contract"]
        self.assertEqual(len(ec["capabilities"]), 12)
        self.assertEqual(set(ec["profiles"]), set(BUNDLE_PROFILE_REQUIREMENTS))

        with tempfile.TemporaryDirectory(prefix="cg_prof_gate_") as td:
            bdir = Path(td) / "base"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                op="gemv",
                quant="q4_0",
                verify=False,
                deep_verify=False,
            )
            # Incomplete single-op bundle MUST fail closed under `--profile llm_dense`
            r_dense = verify_bundle(bdir, strict=False, profile="llm_dense")
            self.assertFalse(r_dense["passed"])
            missing_caps = [f for f in r_dense["failures"] if "BUNDLE_PROFILE_MISSING_CAPABILITY" in f]
            self.assertGreaterEqual(len(missing_caps), 6, missing_caps)
            self.assertTrue(any("embed_lookup" in f for f in missing_caps))
            self.assertTrue(any("gpu_sample" in f for f in missing_caps))

            # Unknown profile fails closed
            r_unk = verify_bundle(bdir, strict=False, profile="nonexistent_profile")
            self.assertFalse(r_unk["passed"])
            self.assertTrue(any("BUNDLE_UNKNOWN_PROFILE" in f for f in r_unk["failures"]))

            # CLI `--profile train_full` fails closed until flash_attn_bwd etc. exist
            p_cli = subprocess.run(
                [sys.executable, str(GPU_DIAG), "bundle-verify", str(bdir), "--no-strict", "--profile", "train_full", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            self.assertEqual(p_cli.returncode, 1)
            cli_rep = json.loads(p_cli.stdout)
            self.assertFalse(cli_rep["passed"])
            self.assertTrue(any("train_flash_attn_bwd" in f for f in cli_rep["failures"]))

            # Real `llm_moe` bundle emitted through orchestrator clears `--strict --profile llm_moe`
            b_moe = Path(td) / "moe_real"
            moe_res = emit_multirung_bundle(
                out_dir=b_moe,
                rungs="r2b_ada",
                profile="llm_moe",
                verify=True,
                deep_verify=True,
            )
            self.assertTrue(moe_res["passed"], moe_res.get("deep_verify"))
            r_moe = verify_bundle(b_moe, strict=True, profile="llm_moe")
            self.assertTrue(r_moe["passed"], r_moe["failures"])

            # Real `llm_hybrid_gdn` bundle emitted through CLI clears `--strict --profile llm_hybrid_gdn`
            b_gdn = Path(td) / "gdn_real"
            p_gdn = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--emit-bundle", str(b_gdn), "--rungs", "r2b_ada", "--profile", "llm_hybrid_gdn", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(p_gdn.returncode, 0, p_gdn.stderr + p_gdn.stdout)
            r_gdn = verify_bundle(b_gdn, strict=True, profile="llm_hybrid_gdn")
            self.assertTrue(r_gdn["passed"], r_gdn["failures"])

    def test_11_ring_abi_header_c11_cpp20_layout_and_autonomous_profile(self) -> None:
        """Emitted `common/cg_ring_abi.h` must compile under strict C11 & C++20 (0 CUDA types) and enforce `autonomous_ring`."""
        with tempfile.TemporaryDirectory(prefix="cg_ring_abi_") as td:
            bdir = Path(td) / "bundle"
            res = emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                op="gemv",
                quant="q4_0",
                verify=False,
                deep_verify=False,
            )
            ring_h = bdir / "common" / "cg_ring_abi.h"
            self.assertTrue(ring_h.is_file())
            self.assertEqual(res["common"]["ring_abi_header"], "common/cg_ring_abi.h")
            self.assertEqual(res["common"]["ring_abi_version"], 1)
            self.assertEqual(len(res["common"]["ring_abi_sha256"]), 64)

            # Verify strict C11 & C++20 compilation with all static_assert(sizeof/offsetof) checks active
            gcc = shutil.which("gcc")
            gxx = shutil.which("g++")
            if gcc:
                c_drv = Path(td) / "abi_c11.c"
                c_drv.write_text(
                    f'#include "{ring_h.as_posix()}"\n'
                    "int main(void) {\n"
                    "    CgHostGpuRingHeader h; h.abi_version = CG_RING_ABI_VERSION; h.telemetry_mask = CG_TELEM_OFF;\n"
                    "    CgTelemetryEvent ev; ev.event_kind = (uint16_t)CG_TELEM_MOE_EXPERTS; ev.expert_ids[0] = 3u;\n"
                    "    CgKvPageXferSlot kv; kv.page_bytes = 4096u; kv.direction = 0u;\n"
                    "    CgWorkspaceReq w; w.align_bytes = 256u;\n"
                    "    return (int)(h.abi_version - 1u) + (ev.expert_ids[0] == 3u ? 0 : 1) + (kv.page_bytes == 4096u ? 0 : 1) + (w.align_bytes == 256u ? 0 : 1);\n"
                    "}\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [gcc, "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_drv), "-o", str(Path(td) / "abi_c11")],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            if gxx:
                cpp_drv = Path(td) / "abi_cpp20.cpp"
                cpp_drv.write_text(
                    f'#define CG_TARGET_RUNG_R2B_ADA 1\n'
                    f'#include "{ring_h.as_posix()}"\n'
                    f'#include "{(bdir / "common" / "dispatch.hpp").as_posix()}"\n'
                    "int main() {\n"
                    "    CgMoeVramRingDesc d{}; d.abi_version = CG_RING_ABI_VERSION; d.vram_mailbox_dev_ptr = 0x1000u;\n"
                    "    static_assert(cg_workspace_bytes_splitk(64, 4096, 4, 4) >= 64u * 4096u * 4u * 4u);\n"
                    "    static_assert(cg_workspace_bytes_splitkv(1, 32, 128, 4) > 0u);\n"
                    "    static_assert(cg_workspace_bytes_ring(64, 256, 4) >= 128u + 64u * 128u + 256u * 64u);\n"
                    "    return (d.vram_mailbox_dev_ptr == 0x1000u) ? 0 : 1;\n"
                    "}\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [gxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp_drv), "-o", str(Path(td) / "abi_cpp20")],
                    capture_output=True,
                    text=True,
                    check=True,
                )

            # Tampering `common/cg_ring_abi.h` MUST fail closed via `BUNDLE_RING_ABI_HASH_MISMATCH`
            d_tamper = Path(td) / "tamper_ring"
            shutil.copytree(bdir, d_tamper)
            (d_tamper / "common" / "cg_ring_abi.h").write_text(ring_h.read_text(encoding="utf-8") + "\n/* drift */\n", encoding="utf-8")
            r_tamper = verify_bundle(d_tamper, strict=False)
            self.assertFalse(r_tamper["passed"])
            self.assertTrue(any("BUNDLE_RING_ABI_HASH_MISMATCH" in f for f in r_tamper["failures"]), r_tamper["failures"])

            # Fail closed on missing `common/cg_ring_abi.h`
            d_miss = Path(td) / "miss_ring"
            shutil.copytree(bdir, d_miss)
            (d_miss / "common" / "cg_ring_abi.h").unlink()
            r_miss = verify_bundle(d_miss, strict=False)
            self.assertFalse(r_miss["passed"])
            self.assertTrue(any("BUNDLE_MISSING_FILE" in f and "cg_ring_abi.h" in f for f in r_miss["failures"]))

            # Profile `autonomous_ring` fails closed without ring_poll_ctrl / ring_commit_ctrl / moe_vram_ring
            r_auto = verify_bundle(bdir, strict=False, profile="autonomous_ring")
            self.assertFalse(r_auto["passed"])
            for cap in ("ring_poll_ctrl", "ring_commit_ctrl", "moe_vram_ring"):
                self.assertTrue(any(cap in f for f in r_auto["failures"]), f"Missing {cap} in {r_auto['failures']}")

            # Real `autonomous_ring` bundle satisfies `--strict --profile autonomous_ring`
            b_ring = Path(td) / "ring_real"
            ring_res = emit_multirung_bundle(
                out_dir=b_ring,
                rungs="r2b_ada",
                profile="autonomous_ring",
                verify=True,
                deep_verify=True,
            )
            self.assertTrue(ring_res["passed"], ring_res.get("deep_verify"))
            r_auto_ok = verify_bundle(b_ring, strict=True, profile="autonomous_ring")
            self.assertTrue(r_auto_ok["passed"], r_auto_ok["failures"])

            # Negative tamper test: non-graph-capture-safe role MUST fail closed under `--profile autonomous_ring`
            d_unsafe = Path(td) / "ring_unsafe"
            shutil.copytree(b_ring, d_unsafe)
            man_p = d_unsafe / "bundle_manifest.json"
            man = json.loads(man_p.read_text(encoding="utf-8"))
            man["roles_spec"]["moe_vram_ring_stream"]["graph_capture_safe"] = False
            man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
            r_unsafe = verify_bundle(d_unsafe, strict=False, profile="autonomous_ring")
            self.assertFalse(r_unsafe["passed"])
            self.assertTrue(any("BUNDLE_NOT_GRAPH_CAPTURE_SAFE" in f for f in r_unsafe["failures"]), r_unsafe["failures"])

    def test_12_kv_classifier_math_guards_and_ue5m3_geometry(self) -> None:
        """4-class KV classifier + 150 MiB ROI gate, Prop 1.1, Theorem 1.1, pure-RoPE reloc guard, ue5m3 geometry."""
        # 4-class classifier
        c_rec = classify_kv_layer(is_recurrent=True, seq_len=131072, n_kv_heads=8, head_dim=128, n_global_layers=32)
        self.assertEqual(c_rec["layer_class"], "RECURRENT")
        self.assertEqual(c_rec["layer_vram_bytes"], 0)
        self.assertFalse(c_rec["recommend_kv_quant"])

        c_swa = classify_kv_layer(sliding_window=4096, seq_len=65536, n_kv_heads=8, head_dim=128, n_global_layers=1)
        self.assertEqual(c_swa["layer_class"], "SWA")
        self.assertEqual(c_swa["eff_seq_tokens"], 4096)
        self.assertFalse(c_swa["recommend_kv_quant"])

        c_idx = classify_kv_layer(seq_len=65536, n_kv_heads=8, head_dim=128, n_global_layers=32, codec_id="k5v5", has_indexer=True)
        self.assertEqual(c_idx["layer_class"], "GLOBAL_INDEXED")
        self.assertTrue(c_idx["recommend_kv_quant"])
        self.assertGreaterEqual(c_idx["hybrid_saved_bytes"], 150 * 1024 * 1024)

        c_sur = classify_kv_layer(seq_len=8192, n_kv_heads=4, head_dim=128, n_global_layers=4, codec_id="k5v5", has_indexer=False)
        self.assertEqual(c_sur["layer_class"], "GLOBAL_SURROGATE")
        self.assertFalse(c_sur["recommend_kv_quant"])

        with self.assertRaises(ValueError):
            classify_kv_layer(codec_id="bad_codec")

        # Prop 1.1: norm_match disabled on any 2-bit axis
        with self.assertRaises(ValueError):
            validate_kv_producer_math("k4v2", norm_match_v=True)
        self.assertTrue(validate_kv_producer_math("k4v2", norm_match_k=True)["valid"])
        self.assertTrue(validate_kv_producer_math("k4v3", norm_match_v=True)["valid"])

        # Theorem 1.1: QJL 1-bit residual strictly <= 3-bit K
        with self.assertRaises(ValueError):
            validate_kv_producer_math("k4v4", qjl_residual=True)
        with self.assertRaises(ValueError):
            validate_kv_producer_math("k5v5", qjl_residual=True)
        self.assertTrue(validate_kv_producer_math("k3v3", qjl_residual=True)["valid"])

        # Uniform K5V5 post-RoPE relocation strictly pure-RoPE + k5v5 + mandatory k_b1 sync
        with self.assertRaises(ValueError):
            validate_kv_producer_math("k5v5", post_rope_reloc=True, is_pure_rope=False)
        with self.assertRaises(ValueError):
            validate_kv_producer_math("k4v4", post_rope_reloc=True, is_pure_rope=True)
        ok_rel = validate_kv_producer_math("k5v5", post_rope_reloc=True, is_pure_rope=True)
        self.assertTrue(ok_rel["requires_k_b1_ballot_sync"])

        # ue5m3 1B scale geometry matches e8m0 (strictly smaller than 2B ue8m7/f16)
        g_u5 = compute_paged_4k_geometry("k5v5_kv", 128, "ue5m3", 32)
        g_e8 = compute_paged_4k_geometry("k5v5_kv", 128, "e8m0", 32)
        g_u8 = compute_paged_4k_geometry("k5v5_kv", 128, "ue8m7", 32)
        self.assertEqual(g_u5["used_bytes"], g_e8["used_bytes"])
        self.assertLess(g_u5["used_bytes"], g_u8["used_bytes"])

        # synthesize_policies wiring + fail-closed validation
        p_lad = synthesize_policies(
            op="norm_quant", epilogue="qknorm_rope_kvstore", quant="k5v5_kv",
            kv_pack="paged_4k", scale_fmt="ue5m3", k_dim=128, sm="sm_89",
        )
        self.assertEqual(p_lad["quant"], "k5v5_kv")
        self.assertEqual(p_lad["scale_fmt"], "ue5m3")
        self.assertEqual(p_lad["kv_pack"], "paged_4k")
        self.assertEqual(p_lad["candidates"][0]["use_paged_4k"], 1)

        p_rel = synthesize_policies(
            op="norm_quant", epilogue="k5v5_post_rope_reloc",
            kv_pack="paged_4k", scale_fmt="ue5m3", k_dim=64, sm="sm_89",
        )
        self.assertEqual(p_rel["quant"], "k5v5_kv")
        self.assertEqual(p_rel["scale_fmt"], "ue5m3")

        with self.assertRaises(ValueError):
            synthesize_policies(op="norm_quant", epilogue="qknorm_rope_kvstore", quant="bmma_1b_screen", k_dim=128, sm="sm_89")
        with self.assertRaises(ValueError):
            synthesize_policies(op="norm_quant", epilogue="qknorm_rope_kvstore", quant="k5v5_kv", scale_fmt="fp8", k_dim=128, sm="sm_89")
        with self.assertRaises(ValueError):
            synthesize_policies(op="norm_quant", epilogue="qknorm_rope_kvstore", quant="k5v5_kv", kv_pack="bogus", k_dim=128, sm="sm_89")
        with self.assertRaises(ValueError):
            synthesize_policies(op="norm_quant", epilogue="k5v5_post_rope_reloc", k_dim=96, sm="sm_89")

    def test_13_attn_verify_paged_parity_retrieve_and_varlen_bidir_contracts(self) -> None:
        """Paged verify parity, IMMA verify, 2-stage retrieval, varlen bidir prefill, SM-starvation gate, attn_imma_s8 & llm_speculative profile."""
        import re

        from gpu_diag_lib.codegen_wave import plan_split_kv
        from gpu_diag_lib.sass_verify import SASS_METHOD_SIGNATURES

        # 1. Explicit 6/5 SM-starvation gate on g0_kv < 5/6 * sm_count
        sp_sat = plan_split_kv(mode="auto", batch_size=1, n_kv_heads=32, n_q_heads=32, seq_len=32768, page_tokens=32, sm_count=34, ctas_per_sm=2)
        sp_bdy = plan_split_kv(mode="auto", batch_size=1, n_kv_heads=29, n_q_heads=29, seq_len=32768, page_tokens=32, sm_count=34, ctas_per_sm=2)
        sp_stv = plan_split_kv(mode="auto", batch_size=1, n_kv_heads=8, n_q_heads=32, seq_len=32768, page_tokens=32, sm_count=34, ctas_per_sm=2)
        self.assertEqual(sp_sat["n_splits"], 1)
        self.assertEqual(sp_bdy["n_splits"], 1)
        self.assertGreater(sp_stv["n_splits"], 1)

        # 2. Verify parity + IMMA + retrieval synthesis & fail-closed validation
        for q_id in ("q8_paged_verify", "k5v5_paged_verify", "k5v5_peel_hi4_verify", "k5v4_paged_verify", "k4v4_paged_verify", "k4v3_verify", "k4v2_verify", "k3v3_verify"):
            p_v = synthesize_policies(op="attn_verify", quant=q_id, head_dim=128, kv_pack="paged_4k", scale_fmt="ue5m3", split_kv="4", part_dtype="i16_ue8m7", sm="sm_61")
            self.assertEqual(p_v["quant"], q_id)
            self.assertEqual(p_v["part_dtype"], "i16_ue8m7")
        p_q15 = synthesize_policies(op="attn_verify", quant="k5v5_paged_verify", head_dim=256, kv_pack="planar", scale_fmt="ue8m7", split_kv="4", part_dtype="q15_16", sm="sm_89")
        self.assertEqual(p_q15["part_dtype"], "q15_16")
        p_im = synthesize_policies(op="attn_verify", quant="k5v5_imma_verify", head_dim=128, kv_pack="paged_4k", scale_fmt="ue8m7", split_kv="4", part_dtype="i16_ue8m7", sm="sm_80")
        self.assertEqual(p_im["candidates"][0]["threads"], 128)
        p_ret = synthesize_policies(op="attn_verify", quant="retrieve_2stage", head_dim=128, page_tokens=32, sm="sm_61")
        self.assertEqual(p_ret["quant"], "retrieve_2stage")

        p_im_q15 = synthesize_policies(op="attn_verify", quant="k5v5_imma_verify", head_dim=64, kv_pack="planar", scale_fmt="f16", split_kv="4", part_dtype="q15_16", sm="sm_89")
        self.assertEqual(p_im_q15["part_dtype"], "q15_16")
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_verify", quant="k5v5_imma_verify", head_dim=128, sm="sm_75")
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_verify", quant="k5v5_verify", head_dim=128, part_dtype="q15_16", sm="sm_89")
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", quant="int8", m_dim=64, n_dim=128, k_dim=128, split_k="4", part_dtype="q15_16", sm="sm_89")
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_verify", quant="k5v5_paged_verify", head_dim=96, sm="sm_89")

        # 3. Varlen/bidir prefill supports D=64..512 across sm_61..sm_120a (dp4a); legacy flash_i8 stays sm_80+
        for bm in ("flash_bidir_varlen", "flash_state_no_q", "flash_state_all_q"):
            for hd in (64, 128, 256, 512):
                pb = synthesize_policies(op="attn_prefill", quant=bm, head_dim=hd, sm="sm_61")
                self.assertEqual(pb["candidates"][0]["head_dim"], hd)
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_prefill", quant="flash_bidir_varlen", head_dim=96, sm="sm_89")
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_prefill", quant="flash_i8", head_dim=128, sm="sm_75")

        # 4. attn_imma_s8 SASS signature strictly rejects scalar I2F/S16/F32.S32/U32/RN & HMMA while allowing nvcc I2F.RP prologue div
        sig = SASS_METHOD_SIGNATURES["attn_imma_s8"]
        f_hmma, f_i2f = re.compile(sig["forbid_any"][0]), re.compile(sig["forbid_any"][1])
        self.assertTrue(f_hmma.search("HMMA.16816.F32 R4, R2, R6, R4 ;"))
        for bad in ("I2F R5, R6 ;", "I2F.S16 R5, R6 ;", "I2F.F32.S32 R5, R6 ;", "I2F.U32 R5, R6 ;", "I2F.RN R5, R6 ;"):
            self.assertIsNotNone(f_i2f.search(bad), bad)
        for ok in ("I2F.RP R5, R6 ;", "I2FP.F32.S32 R25, R24 ;"):
            self.assertIsNone(f_i2f.search(ok), ok)

        # 5. bundle-verify --profile llm_speculative fail-closed + complete acceptance check on a real bundle
        with tempfile.TemporaryDirectory(prefix="cg_spec_prof_") as td:
            bdir = Path(td)
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                op="attn_verify",
                quant="k5v5_paged_verify",
                head_dim=128,
                verify=False,
                deep_verify=False,
            )
            r_miss = verify_bundle(bdir, strict=False, profile="llm_speculative")
            self.assertFalse(r_miss["passed"])
            miss_caps = [f for f in r_miss["failures"] if "BUNDLE_PROFILE_MISSING_CAPABILITY" in f]
            self.assertTrue(any("attn_decode" in f for f in miss_caps), miss_caps)
            self.assertTrue(any("spec_accept_reject" in f for f in miss_caps), miss_caps)
            self.assertTrue(any("lm_head_screen" in f for f in miss_caps), miss_caps)

            b_spec = Path(td) / "spec_real"
            p_spec = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--emit-bundle", str(b_spec), "--rungs", "r2b_ada", "--profile", "llm_speculative", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(p_spec.returncode, 0, p_spec.stderr + p_spec.stdout)
            r_full = verify_bundle(b_spec, strict=True, profile="llm_speculative")
            self.assertTrue(r_full["passed"], r_full["failures"])
            spec_man = json.loads((b_spec / "bundle_manifest.json").read_text(encoding="utf-8"))
            ad_k = next(k for k in spec_man["rungs"]["r2b_ada"]["kernels"] if k["role"] == "attn_decode")
            ad_src = (b_spec / ad_k["path"]).read_text(encoding="utf-8")
            self.assertNotIn("AttnExpCodyWaite", ad_src)
            self.assertIn("AttnExpHwEx2", ad_src)

    def test_14_attn_mla_swa_softcap_sinks_contracts(self) -> None:
        """MLA decode, SWA ring, Gemma tanh softcap, attention sinks, fail-closed guards, and llm_mla profile."""
        from gpu_diag_lib.codegen_codec_registry import ENGINE_KERNEL_CONTRACT, resolve_quant_alias
        from gpu_diag_lib.codegen_policy import ATTN_MLA_SWA_MODES
        from gpu_diag_lib.codegen_tool_parts.render import render_kernel_source

        cap = next(c for c in ENGINE_KERNEL_CONTRACT if c["capability"] == "attn_mla_swa_softcap_sinks")
        self.assertEqual(cap["status"], "implemented")

        # 1. Non-aliasing, default head_dim, portable legacy vs sm_75+ tanh lowering, and literal ABI fields
        for op_name in ("attn_decode", "attn_verify"):
            for mode in ATTN_MLA_SWA_MODES:
                resolved, note = resolve_quant_alias(op_name, mode, sm_num=89)
                self.assertEqual(resolved, mode, f"Alias leaked on {op_name}/{mode}: {note}")
                pl_89 = synthesize_policies(op=op_name, sm="sm_89", quant=mode, split_kv="4")
                self.assertIn(mode, pl_89["kernel_name"])
                exp_hd = 512 if mode == "mla_decode" else 128
                self.assertEqual(pl_89["candidates"][0]["head_dim"], exp_hd)
                src_89 = render_kernel_source(plan=pl_89, cand=pl_89["candidates"][0], kernel_name=pl_89["kernel_name"], standalone=True)
                self.assertTrue(src_89.isascii())
                self.assertNotIn("__CUDA_ARCH__", src_89)
                self.assertIn("tanh.approx.f32", src_89)
                for abi_tok in ("win_len", "softcap", "sinks_ptr"):
                    self.assertIn(abi_tok, src_89)

                pl_61 = synthesize_policies(op=op_name, sm="sm_61", quant=mode, split_kv="off")
                src_61 = render_kernel_source(plan=pl_61, cand=pl_61["candidates"][0], kernel_name=pl_61["kernel_name"], standalone=True)
                self.assertIn("tanhf(", src_61)
                self.assertNotIn("tanh.approx.f32", src_61)
                self.assertNotIn(".evict_first", src_61)

        # 2. Fail-closed parameter validation
        for op_name in ("attn_decode", "attn_verify"):
            with self.assertRaises(ValueError):
                synthesize_policies(op=op_name, sm="sm_89", quant="mla_decode", io_dtype="i8_ue8m7")
            with self.assertRaises(ValueError):
                synthesize_policies(op=op_name, sm="sm_89", quant="swa_decode", kv_pack="paged_4k")
            with self.assertRaises(ValueError):
                synthesize_policies(op=op_name, sm="sm_89", quant="softcap_sinks", head_dim=96)
            with self.assertRaises(ValueError):
                synthesize_policies(op=op_name, sm="sm_89", quant="mla_decode", threads=512)
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_verify", sm="sm_89", quant="mla_decode", split_kv="4", part_dtype="i16_ue8m7")

        # 3. bundle-verify --profile llm_mla fail-closed + complete bundle acceptance + multi-rung ABI parity
        with tempfile.TemporaryDirectory(prefix="cg_mla_prof_") as td:
            bdir = Path(td)
            b_res = emit_multirung_bundle(
                out_dir=bdir,
                rungs="r0_dp4a,r1_turing,r2b_ada",
                op="attn_decode",
                quant="mla_decode",
                head_dim=512,
                verify=False,
                deep_verify=False,
            )
            self.assertTrue(b_res["passed"], b_res)
            r_miss = verify_bundle(bdir, strict=False, profile="llm_mla")
            self.assertFalse(r_miss["passed"])
            miss_caps = [f for f in r_miss["failures"] if "BUNDLE_PROFILE_MISSING_CAPABILITY" in f]
            self.assertTrue(any("attn_prefill_mla" in f for f in miss_caps), miss_caps)

            b_mla = Path(td) / "mla_real"
            p_mla = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--emit-bundle", str(b_mla), "--rungs", "r2b_ada", "--profile", "llm_mla", "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            self.assertEqual(p_mla.returncode, 0, p_mla.stderr + p_mla.stdout)
            r_full = verify_bundle(b_mla, strict=True, profile="llm_mla")
            self.assertTrue(r_full["passed"], r_full["failures"])
            mla_man = json.loads((b_mla / "bundle_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(mla_man["roles_spec"]["attn_decode"]["mode"], "mla_decode")
            self.assertEqual(mla_man["roles_spec"]["attn_prefill"]["mode"], "mla_i8")
            mla_ad = next(k for k in mla_man["rungs"]["r2b_ada"]["kernels"] if k["role"] == "attn_decode")
            mla_src = (b_mla / mla_ad["path"]).read_text(encoding="utf-8")
            # SM80+ MLA decode uses IMMA zero-MUFU Cody-Waite path; pre-SM80 DP4A MLA keeps AttnExpHwEx2.
            self.assertIn("attn_mla_decode_imma", mla_src)
            self.assertIn("AttnExpCodyWaite", mla_src)
            self.assertNotIn("AttnExpHwEx2", mla_src)
            self.assertEqual(mla_man["roles_spec"]["attn_decode"]["kv_contract"]["fast_exp"], "cody_waite")
            turing_mla_src = (bdir / "rungs" / "r1_turing" / "attn_decode.cu").read_text(encoding="utf-8")
            self.assertIn("AttnExpHwEx2", turing_mla_src)
            self.assertNotIn("AttnExpCodyWaite", turing_mla_src)

