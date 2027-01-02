"""Capability DAG, regime basis, C++20 cold selector parity, and adversarial bypass tests (01..06)."""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from ...fixtures import load_fixture
from .common import (
    BUNDLE_SCHEMA_VERSION,
    GPU_DIAG,
    RUNG_CAPABILITY_DAG,
    SKILL_DIR,
    _make_variant,
    _rehash_variant,
    can_rung_inherit_variant,
    compute_abi_sha256,
    compute_table_sha256,
    emit_multirung_bundle,
    extract_global_c_abi,
    isa_features_to_mask,
    score_offline_candidate,
    select_cold_variant,
    select_regime_candidates,
    verify_bundle,
)


class RegimeAndGateMixin:
    def test_01_capability_dag_blocks_illegal_isa_and_resource_inheritance(self) -> None:
        """IMMA.S4/BMMA must be blocked on Hopper/Blackwell; >100 KiB / >48w must be blocked on sm_86/89/120a."""
        v_s4 = _make_variant(symbol="k_s4", isa_feats=["imma_s4", "cp_async"])
        for legal in ("r1_turing", "r2_ampere", "r2_ampere_dc", "r2b_ada"):
            if legal == "r1_turing":
                v_t = _make_variant(symbol="k_s4_t", isa_feats=["imma_s4"])
                ok, rsn = can_rung_inherit_variant(legal, v_t)
            else:
                ok, rsn = can_rung_inherit_variant(legal, v_s4)
            self.assertTrue(ok, f"{legal} should support imma_s4: {rsn}")
        for illegal in ("r0_dp4a", "r0b_volta", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
            ok, rsn = can_rung_inherit_variant(illegal, v_s4)
            self.assertFalse(ok, f"{illegal} must reject imma_s4")
            self.assertIn("imma_s4", rsn)

        v_bmma = _make_variant(symbol="k_bmma", isa_feats=["bmma_xor"])
        for illegal in ("r0_dp4a", "r0b_volta", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
            ok, _ = can_rung_inherit_variant(illegal, v_bmma)
            self.assertFalse(ok, f"{illegal} must reject bmma_xor")

        v_big_smem = _make_variant(symbol="k_big_smem", smem=131072, isa_feats=["imma_s8"])
        for dc_rung in ("r2_ampere_dc", "r3_hopper", "r4_bw_dc"):
            ok, rsn = can_rung_inherit_variant(dc_rung, v_big_smem)
            self.assertTrue(ok, f"{dc_rung} should allow 128 KiB SMEM: {rsn}")
        for rtx_rung in ("r2_ampere", "r2b_ada", "r5_bw_rtx"):
            ok, rsn = can_rung_inherit_variant(rtx_rung, v_big_smem)
            self.assertFalse(ok, f"{rtx_rung} must reject 128 KiB SMEM (>100 KiB cap)")
            self.assertIn("SMEM", rsn)

        v_64w = _make_variant(symbol="k_64w", threads=256, min_blocks=8, smem=16384, isa_feats=["imma_s8"])
        self.assertTrue(can_rung_inherit_variant("r2_ampere_dc", v_64w)[0])
        self.assertTrue(can_rung_inherit_variant("r3_hopper", v_64w)[0])
        for rtx_rung in ("r2_ampere", "r2b_ada", "r5_bw_rtx"):
            ok, rsn = can_rung_inherit_variant(rtx_rung, v_64w)
            self.assertFalse(ok, f"{rtx_rung} must reject 64 warps (>48w cap)")
            self.assertIn("warps", rsn)

    def test_02_regime_basis_dedup_and_offline_scorer_ranking(self) -> None:
        """Regime basis must cap at 6 orthogonal deduplicated slots; offline scorer must reject spills/cliffs."""
        cands = [
            {"name": "c_tiny", "bm": 16, "bn": 64, "bk": 64, "threads": 128, "min_ctas": 2, "max_regs": 96, "stages": 2},
            {"name": "c_tiny_dup", "bm": 16, "bn": 64, "bk": 64, "threads": 128, "min_ctas": 2, "max_regs": 96, "stages": 2},
            {"name": "c_small", "bm": 64, "bn": 64, "bk": 64, "threads": 256, "min_ctas": 3, "max_regs": 80, "stages": 2},
            {"name": "c_mid", "bm": 128, "bn": 64, "bk": 64, "threads": 256, "min_ctas": 2, "max_regs": 128, "stages": 2},
            {"name": "c_large", "bm": 128, "bn": 128, "bk": 64, "threads": 256, "min_ctas": 2, "max_regs": 128, "stages": 3},
            {"name": "c_large2", "bm": 128, "bn": 128, "bk": 128, "threads": 256, "min_ctas": 1, "max_regs": 128, "stages": 2},
            {"name": "c_sk", "bm": 64, "bn": 64, "bk": 64, "threads": 256, "min_ctas": 2, "max_regs": 96, "stages": 2, "split_k": 4},
            {"name": "c_extra", "bm": 64, "bn": 128, "bk": 64, "threads": 256, "min_ctas": 2, "max_regs": 128, "stages": 3},
        ]
        picked = select_regime_candidates(cands, variants_mode="regime", max_variants=6)
        self.assertLessEqual(len(picked), 6)
        names = [c["name"] for _, c in picked]
        self.assertNotIn("c_tiny_dup", names, "Exact duplicate candidate must be deduplicated")
        regimes = {r for r, _ in picked}
        self.assertTrue({"decode_low_m", "small_m", "mid_m", "prefill_large_m", "sm_starved_splitk"}.issubset(regimes))

        clean = score_offline_candidate(
            cand={"bm": 128, "bn": 64, "bk": 64, "est_occupancy_pct": 50.0, "max_regs": 80},
            ptx_row={"regs": 77, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "occupancy_pct": 50.0, "occ_cliff": None},
            sass_metrics={"total_insts": 1020, "imad_wide_hi_ops": 0, "mufu_ops": 0, "scalar_f2i_i2f_ops": 0, "smem_byte_wide_ops": 0},
            faial_ok=True,
        )
        spilled = score_offline_candidate(
            cand={"bm": 128, "bn": 64, "bk": 64, "est_occupancy_pct": 50.0, "max_regs": 80},
            ptx_row={"regs": 77, "stack_bytes": 16, "spill_stores": 2, "spill_loads": 2, "occupancy_pct": 50.0, "occ_cliff": None},
            sass_metrics={"total_insts": 1020},
            faial_ok=True,
        )
        cliffed = score_offline_candidate(
            cand={"bm": 128, "bn": 64, "bk": 64, "est_occupancy_pct": 33.3, "max_regs": 96},
            ptx_row={"regs": 82, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "occupancy_pct": 33.3, "occ_cliff": "80->82"},
            sass_metrics={"total_insts": 1020},
            faial_ok=True,
        )
        faial_bad = score_offline_candidate(
            cand={"bm": 128, "bn": 64, "bk": 64, "est_occupancy_pct": 50.0, "max_regs": 80},
            ptx_row={"regs": 77, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "occupancy_pct": 50.0, "occ_cliff": None},
            sass_metrics={"total_insts": 900},
            faial_ok=False,
        )
        self.assertGreater(clean, cliffed)
        self.assertGreater(cliffed, spilled)
        self.assertGreater(cliffed, faial_bad)

    def test_03_python_cpp20_cold_selector_differential_parity(self) -> None:
        """Compiled C++20 `cg_select_variant` from generated `dispatch.hpp` MUST match Python `select_cold_variant` 100%."""
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available for C++20 differential test")

        with tempfile.TemporaryDirectory(prefix="cg_cpp20_diff_") as td:
            bdir = Path(td) / "bundle"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                op="gemv",
                quant="q4_0",
                verify=False,
                deep_verify=False,
            )
            variants = [
                _make_variant(symbol="v0_tiny", bm=16, bn=64, split_k=1, threads=128, min_blocks=4, smem=16384, min_m=1, max_m=16, isa_feats=["imma_s8"]),
                _make_variant(symbol="v1_small", bm=64, bn=64, split_k=1, threads=256, min_blocks=3, smem=32768, min_m=17, max_m=64, isa_feats=["imma_s8", "cp_async"]),
                _make_variant(symbol="v2_sk", bm=64, bn=64, split_k=4, threads=256, min_blocks=2, smem=32768, min_m=17, max_m=64, isa_feats=["imma_s8", "cp_async"]),
                _make_variant(symbol="v3_s4_mid", bm=128, bn=64, split_k=1, threads=256, min_blocks=3, smem=49152, min_m=65, max_m=256, isa_feats=["imma_s4", "cp_async"]),
                _make_variant(symbol="v4_dc_large", bm=128, bn=128, split_k=1, threads=256, min_blocks=8, smem=131072, min_m=257, max_m=0, isa_feats=["imma_s8", "cp_async"]),
                _make_variant(symbol="v5_rtx_large", bm=128, bn=128, split_k=1, threads=256, min_blocks=2, smem=65536, min_m=257, max_m=0, isa_feats=["imma_s8", "cp_async"]),
            ]
            ada_mask = isa_features_to_mask(RUNG_CAPABILITY_DAG["r2b_ada"]["supported_isa_features"])
            hopper_mask = isa_features_to_mask(RUNG_CAPABILITY_DAG["r3_hopper"]["supported_isa_features"])
            pascal_mask = isa_features_to_mask(RUNG_CAPABILITY_DAG["r0_dp4a"]["supported_isa_features"])

            cases = [
                # (m, n, k, sm_count, max_smem, max_warps, isa_mask)
                (1, 4096, 4096, 34, 102400, 48, ada_mask),
                (16, 4096, 4096, 34, 102400, 48, ada_mask),
                (32, 128, 4096, 128, 102400, 48, ada_mask),      # SM-starved on 128-SM 4090 -> split_k v2
                (32, 8192, 4096, 34, 102400, 48, ada_mask),      # Saturated on 34-SM 4060 Ti -> non-split v1
                (128, 4096, 4096, 34, 102400, 48, ada_mask),     # Ada supports imma_s4 -> v3
                (128, 4096, 4096, 132, 232448, 64, hopper_mask), # Hopper lacks imma_s4 -> must skip v3!
                (2048, 4096, 4096, 34, 102400, 48, ada_mask),    # Ada 100 KiB/48w -> must skip v4, pick v5
                (2048, 16384, 4096, 132, 232448, 64, hopper_mask),  # Hopper 227 KiB/64w (g0=2048 >= 132*8) -> picks v4
                (2048, 4096, 4096, 28, 98304, 64, pascal_mask),  # Pascal lacks imma_s8 -> fail-closed -1!
                (64, 64, 128, 128, 102400, 48, ada_mask),        # K < 256 -> not split_k
                (512, 4096, 4096, 34, 65536, 48, ada_mask),      # Exact 64 KiB boundary
                (512, 4096, 4096, 34, 16384, 48, ada_mask),      # Only v0 fits SMEM
            ]
            v_inits = ",\n    ".join(
                f'CgVariantDesc{{"{v["symbol"]}", {v["tile"]["bm"]}, {v["tile"]["bn"]}, {v["tile"]["bk"]}, '
                f'{v["tile"]["split_k"]}, {v["launch"]["threads_per_cta"]}, {v["launch"]["min_blocks_per_sm"]}, '
                f'{v["launch"]["static_smem_bytes"]}, 0, {v["regime_bounds"]["min_m"]}, '
                f'{v["regime_bounds"]["max_m"]}, {v["required_isa_mask"]}u}}'
                for v in variants
            )
            c_inits = ",\n    ".join(
                f"{{{m}, {n}, {k}, {sm}, {smem}, {w}, {mask}u}}"
                for (m, n, k, sm, smem, w, mask) in cases
            )
            driver = Path(td) / "diff_driver.cpp"
            driver.write_text(
                load_fixture("codegen/bundle_gate/cold_selector_diff_driver_tmpl.cpp")
                .replace("@@DISPATCH_HPP@@", (bdir / "common" / "dispatch.hpp").as_posix())
                .replace("@@V_INITS@@", v_inits)
                .replace("@@C_INITS@@", c_inits)
                .replace("@@N_CASES@@", str(len(cases)))
                .replace("@@N_VARS@@", str(len(variants))),
                encoding="utf-8",
            )
            exe = Path(td) / "diff_driver"
            subprocess.run(
                [gxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(driver), "-o", str(exe)],
                capture_output=True,
                text=True,
                check=True,
            )
            out = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
            cpp_results = [int(x.strip()) for x in out.stdout.strip().splitlines()]
            py_results = [
                select_cold_variant(
                    variants, m_dim=m, n_dim=n, k_dim=k, sm_count=sm, max_smem_per_sm=smem, max_warps_per_sm=w, isa_mask=mask,
                )
                for (m, n, k, sm, smem, w, mask) in cases
            ]
            self.assertEqual(cpp_results, py_results)
            self.assertEqual(py_results[8], -1, "Infeasible ISA must fail closed with -1")
            self.assertEqual(py_results[2], 2, "SM-starved 128-SM must select split_k v2")
            self.assertEqual(py_results[3], 1, "Saturated 34-SM must select non-split v1")
            self.assertEqual(py_results[4], 3, "Ada supports imma_s4 -> v3")
            self.assertNotEqual(py_results[5], 3, "Hopper lacks imma_s4 -> must skip v3")
            self.assertEqual(py_results[6], 5, "Ada 100 KiB/48w -> v5")
            self.assertEqual(py_results[7], 4, "Hopper 227 KiB/64w -> v4")

    def test_04_all_ext_9_rungs_single_op_shared_abi_and_strict_rejects_unverified(self) -> None:
        """`--op gemv --quant q4_0 --rungs all_ext` must emit all 9 rungs (incl. sm_70/sm_80) with 1 identical ABI."""
        with tempfile.TemporaryDirectory(prefix="cg_all_ext_") as td:
            bdir = Path(td) / "bundle"
            res = emit_multirung_bundle(
                out_dir=bdir,
                rungs="all_ext",
                op="gemv",
                quant="q4_0",
                verify=False,
                deep_verify=False,
            )
            self.assertTrue(res["passed"])
            self.assertEqual(res["schema_version"], BUNDLE_SCHEMA_VERSION)
            self.assertIn("r0b_volta", res["emitted_rungs"])
            self.assertIn("r2_ampere_dc", res["emitted_rungs"])
            self.assertEqual(len(res["emitted_rungs"]), 9)
            abi_shas = {
                res["rungs"][r]["role_tables"]["gemv"]["variants"][0]["abi_sha256"]
                for r in res["emitted_rungs"]
            }
            self.assertEqual(len(abi_shas), 1, "All 9 rungs must share one identical C ABI SHA-256")
            self.assertEqual(next(iter(abi_shas)), res["roles_spec"]["gemv"]["abi_sha256"])

            # Non-strict accepts unverified structure/ABI/capability/portability
            rep_loose = verify_bundle(bdir, strict=False, check_fatbins=False)
            self.assertTrue(rep_loose["passed"], f"Non-strict failed: {rep_loose['failures']}")
            self.assertEqual(rep_loose["checked_abi"], 9)

            # Strict MUST fail closed on unverified bundle!
            rep_strict = verify_bundle(bdir, strict=True, check_fatbins=False)
            self.assertFalse(rep_strict["passed"])
            self.assertTrue(any("BUNDLE_UNVERIFIED" in f for f in rep_strict["failures"]))

    def test_05_live_regime_bundle_cmake_fatbins_and_all_adversarial_bypasses(self) -> None:
        """Live CLI `--op imma --quant nvfp4_qmma --variants regime` + CMake `cg_fatbins` + 9 adversarial tamper tests."""
        with tempfile.TemporaryDirectory(prefix="cg_gate_e2e_") as td:
            bdir = Path(td) / "bundle"
            p_emit = subprocess.run(
                [
                    sys.executable,
                    str(GPU_DIAG),
                    "codegen",
                    "--op",
                    "imma",
                    "--quant",
                    "nvfp4_qmma",
                    "--rungs",
                    "r2b_ada",
                    "--variants",
                    "regime",
                    "--emit-bundle",
                    str(bdir),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=240,
            )
            self.assertEqual(p_emit.returncode, 0, f"codegen emit failed:\n{p_emit.stdout}\n{p_emit.stderr}")

            # 1. Strict CLI bundle-verify PASS
            p_ver = subprocess.run(
                [sys.executable, str(GPU_DIAG), "bundle-verify", str(bdir), "--json"],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            self.assertEqual(p_ver.returncode, 0, f"bundle-verify failed:\n{p_ver.stdout}\n{p_ver.stderr}")
            ver_json = json.loads(p_ver.stdout)
            self.assertTrue(ver_json["passed"])
            self.assertGreaterEqual(ver_json["checked_variants"], 2)
            self.assertEqual(ver_json["checked_abi"], ver_json["checked_variants"])

            # 2. Live CMake build of cg_kernels + cg_fatbins + --check-fatbins PASS
            if shutil.which("cmake") and shutil.which("nvcc"):
                build_dir = Path(td) / "build"
                subprocess.run(
                    ["cmake", "-S", str(bdir), "-B", str(build_dir), "-DCG_TARGET_RUNG=r2b_ada"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=120,
                )
                subprocess.run(
                    ["cmake", "--build", str(build_dir), "--target", "cg_kernels", "cg_fatbins"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=180,
                )
                p_fb = subprocess.run(
                    [sys.executable, str(GPU_DIAG), "bundle-verify", str(bdir), "--check-fatbins", "--json"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
                self.assertEqual(p_fb.returncode, 0, f"--check-fatbins failed:\n{p_fb.stdout}\n{p_fb.stderr}")
                fb_json = json.loads(p_fb.stdout)
                self.assertTrue(fb_json["passed"])
                self.assertGreaterEqual(fb_json["checked_fatbins"], 1)

            # Helper to clone clean bundle for isolated adversarial tamper mutations
            base_manifest = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))

            def _clone(name: str) -> tuple[Path, dict[str, Any]]:
                dst = Path(td) / name
                shutil.copytree(bdir, dst)
                return dst, copy.deepcopy(base_manifest)

            def _write_man(dst: Path, man: dict[str, Any]) -> None:
                (dst / "bundle_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

            # Adv-1: fast_verify_only bypass under --strict
            d1, m1 = _clone("adv_fast_verify")
            m1["fast_verify_only"] = True
            _write_man(d1, m1)
            r1 = verify_bundle(d1, strict=True)
            self.assertFalse(r1["passed"])
            self.assertTrue(any("BUNDLE_FAST_VERIFY_BYPASS" in f for f in r1["failures"]))
            self.assertTrue(verify_bundle(d1, strict=False)["passed"])

            # Adv-2: ABI parameter drift in .cu (int m_dim -> float m_dim)
            d2, _ = _clone("adv_abi_drift")
            cu2 = d2 / "rungs" / "r2b_ada" / "imma.cu"
            cu2_txt = cu2.read_text(encoding="utf-8")
            self.assertIn("int m_dim", cu2_txt)
            cu2.write_text(cu2_txt.replace("int m_dim", "float m_dim", 1), encoding="utf-8")
            r2 = verify_bundle(d2, strict=True)
            self.assertFalse(r2["passed"])
            self.assertTrue(
                any(("BUNDLE_ABI_MISMATCH" in f or "BUNDLE_ABI_MANIFEST_DRIFT" in f) for f in r2["failures"]),
                f"Expected ABI mismatch, got: {r2['failures']}",
            )

            # Adv-3: Illegal ISA inheritance (imma_s4 claimed on r3_hopper)
            d3, m3 = _clone("adv_illegal_isa")
            m3["emitted_rungs"] = ["r3_hopper"]
            m3["rungs"]["r3_hopper"] = m3["rungs"].pop("r2b_ada")
            (d3 / "rungs" / "r2b_ada").rename(d3 / "rungs" / "r3_hopper")
            v3_0 = m3["rungs"]["r3_hopper"]["role_tables"]["imma"]["variants"][0]
            v3_0["rung"] = "r3_hopper"
            v3_0["path"] = "rungs/r3_hopper/imma.cu"
            v3_0["required_isa_features"] = ["imma_s4"]
            v3_0["required_isa_mask"] = isa_features_to_mask(["imma_s4"])
            _rehash_variant(v3_0)
            v3_1 = m3["rungs"]["r3_hopper"]["role_tables"]["imma"]["variants"][1]
            v3_1["rung"] = "r3_hopper"
            v3_1["path"] = "rungs/r3_hopper/imma.cu"
            m3["rungs"]["r3_hopper"]["role_tables"]["imma"]["table_sha256"] = compute_table_sha256([v3_0, v3_1])
            _write_man(d3, m3)
            r3 = verify_bundle(d3, strict=False)
            self.assertFalse(r3["passed"])
            self.assertTrue(any("BUNDLE_ILLEGAL_RUNG_CAP" in f for f in r3["failures"]), r3["failures"])

            # Adv-4: Illegal SMEM >100 KiB on r2b_ada
            d4, m4 = _clone("adv_illegal_smem")
            v4_0 = m4["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"][0]
            v4_0["launch"]["static_smem_bytes"] = 131072
            _rehash_variant(v4_0)
            m4["rungs"]["r2b_ada"]["role_tables"]["imma"]["table_sha256"] = compute_table_sha256(
                m4["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"]
            )
            _write_man(d4, m4)
            r4 = verify_bundle(d4, strict=False)
            self.assertFalse(r4["passed"])
            self.assertTrue(any("BUNDLE_ILLEGAL_RUNG_CAP" in f for f in r4["failures"]), r4["failures"])

            # Adv-5: Spills + audit_ok=False + faial_ok=False without allowlist skip
            d5, m5 = _clone("adv_ver_gates")
            v5_0 = m5["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"][0]
            v5_0["verification"]["spills"] = 4
            v5_0["verification"]["audit_ok"] = False
            v5_0["verification"]["faial_ok"] = False
            v5_0["verification"]["faial_skip_reason"] = "BOGUS_EXCUSE"
            _write_man(d5, m5)
            r5 = verify_bundle(d5, strict=True)
            self.assertFalse(r5["passed"])
            for code in ("BUNDLE_SPILL_OR_STACK", "BUNDLE_AUDIT_NOT_OK", "BUNDLE_FAIAL_NOT_OK"):
                self.assertTrue(any(code in f for f in r5["failures"]), f"Missing {code} in {r5['failures']}")

            # Adv-6: Duplicate variant config in role_tables
            d6, m6 = _clone("adv_dup_variant")
            vlist6 = m6["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"]
            v_dup = copy.deepcopy(vlist6[0])
            v_dup["variant_id"] = "v_dup"
            vlist6.append(v_dup)
            m6["rungs"]["r2b_ada"]["role_tables"]["imma"]["table_sha256"] = compute_table_sha256(vlist6)
            _write_man(d6, m6)
            r6 = verify_bundle(d6, strict=False)
            self.assertFalse(r6["passed"])
            self.assertTrue(any("BUNDLE_DUPLICATE_VARIANT" in f for f in r6["failures"]), r6["failures"])

            # Adv-7: Tampered table_sha256 and config_sha256
            d7, m7 = _clone("adv_bad_hashes")
            m7["rungs"]["r2b_ada"]["role_tables"]["imma"]["table_sha256"] = "0" * 64
            m7["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"][0]["config_sha256"] = "f" * 64
            _write_man(d7, m7)
            r7 = verify_bundle(d7, strict=False)
            self.assertFalse(r7["passed"])
            self.assertTrue(any("BUNDLE_TABLE_HASH_MISMATCH" in f for f in r7["failures"]))
            self.assertTrue(any("BUNDLE_CONFIG_HASH_MISMATCH" in f for f in r7["failures"]))

            # Adv-8: Forbidden #if __CUDA_ARCH__, brand leak, and skill path leak
            d8, _ = _clone("adv_portability")
            cu8 = d8 / "rungs" / "r2b_ada" / "imma.cu"
            brand_tok = "ci" + "nq-rs"
            cu8.write_text(
                cu8.read_text(encoding="utf-8")
                + f"\n#if __CUDA_ARCH__ >= 800\n// {brand_tok} {SKILL_DIR}\n#endif\n",
                encoding="utf-8",
            )
            r8 = verify_bundle(d8, strict=False)
            self.assertFalse(r8["passed"])
            for code in ("BUNDLE_CUDA_ARCH_GUARD", "BUNDLE_BRAND_LEAK", "BUNDLE_SKILL_PATH_LEAK"):
                self.assertTrue(any(code in f for f in r8["failures"]), f"Missing {code} in {r8['failures']}")

            # Adv-9: Ghost symbol missing from compiled cubin ELF under --check-fatbins
            if (bdir / "rungs" / "r2b_ada" / "imma.cubin").is_file():
                d9, m9 = _clone("adv_ghost_fatbin")
                v9_0 = m9["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"][0]
                v9_0["two_stage_reduce_symbol"] = "k_ghost_symbol_not_in_cubin"
                m9["rungs"]["r2b_ada"]["role_tables"]["imma"]["table_sha256"] = compute_table_sha256(
                    m9["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"]
                )
                _write_man(d9, m9)
                r9 = verify_bundle(d9, strict=False, check_fatbins=True)
                self.assertFalse(r9["passed"])
                self.assertTrue(any("BUNDLE_FATBIN_MISSING_SYMBOL" in f for f in r9["failures"]), r9["failures"])

    def test_06_extract_global_c_abi_handles_launch_bounds_and_restrict(self) -> None:
        """Tree-sitter C ABI extractor must strip `__restrict__`, normalize pointers/scalars, and hash deterministically."""
        src_a = """
extern "C" __global__ __launch_bounds__(256, 3)
void k_demo(const uint8_t* __restrict__ x, float* __restrict__ y, int m, unsigned int flags) {}
"""
        src_b = """
extern "C" __global__
void k_demo(const uint8_t *a, float *b, int32_t rows, uint32_t mask) {}
"""
        src_bad = """
extern "C" __global__
void k_demo(const uint8_t *a, float *b, float rows, uint32_t mask) {}
"""
        pa = extract_global_c_abi(src_a, "k_demo")
        pb = extract_global_c_abi(src_b, "k_demo")
        pbad = extract_global_c_abi(src_bad, "k_demo")
        self.assertIsNotNone(pa)
        self.assertIsNotNone(pb)
        self.assertIsNotNone(pbad)
        self.assertEqual(compute_abi_sha256(pa or []), compute_abi_sha256(pb or []))
        self.assertNotEqual(compute_abi_sha256(pa or []), compute_abi_sha256(pbad or []))

