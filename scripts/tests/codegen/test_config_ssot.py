"""Unit tests for `config/*.toml` declarative SSoT loader and fail-closed schema validation."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.config_loader import (  # noqa: E402
    REQUIRED_CONFIG_FILES,
    load_candidates_cfg,
    load_codecs_cfg,
    load_domains_and_naming_cfg,
    load_hw_pipe_model_cfg,
    load_kernel_wiring_cfg,
    load_profiles_and_perf_cfg,
    load_quant_catalog_cfg,
    load_rungs_cfg,
    validate_skill_configs,
)


class ConfigSsotTests(unittest.TestCase):
    def test_live_configs_pass_referential_integrity(self) -> None:
        errs = validate_skill_configs(SKILL_DIR)
        self.assertEqual(errs, [], errs)
        dn = load_domains_and_naming_cfg()
        rg = load_rungs_cfg()
        cd = load_codecs_cfg()
        pp = load_profiles_and_perf_cfg()
        hp = load_hw_pipe_model_cfg()
        cn = load_candidates_cfg()
        qc = load_quant_catalog_cfg()
        kw = load_kernel_wiring_cfg()
        self.assertIn("cuda/candidates.toml", REQUIRED_CONFIG_FILES)
        self.assertEqual(len(rg["rung_order"]), 9)
        self.assertEqual(set(hp["pipes"].keys()), set(rg["rung_order"]))
        self.assertEqual(set(rg["rung_isa_required_features"].keys()), set(qc["modes"]["rung_isa"]))
        self.assertIn("imma", cn)
        self.assertIn("non_imma", cn)
        self.assertEqual(set(qc["catalog_ops"].keys()), set(qc["supported_ops"]))
        self.assertIn("op_primitive_sets", kw)
        self.assertIn("op_section_sets", kw)
        self.assertIn("io_dtype_prims", kw)
        self.assertIn("swapab_epilogue_sections", kw)
        self.assertIn("fitq2_fam_names", kw)
        self.assertIn("backends.toml", REQUIRED_CONFIG_FILES)
        self.assertIn("bundle_roles.toml", REQUIRED_CONFIG_FILES)
        self.assertIn("pipeline_graph.toml", REQUIRED_CONFIG_FILES)
        self.assertEqual(len(cd["kv_codec_order"]), 9)
        self.assertEqual(len(pp["profile_order"]), 12)
        self.assertIn("repack", pp["profile_order"])
        self.assertIn("requant", pp["profile_order"])
        self.assertIn("llm_frontier", pp["profile_order"])
        self.assertIn("llm_diffusion", pp["profile_order"])
        self.assertEqual(len(qc["supported_ops"]), len(dn["op_domains"]))
        self.assertIn("train_bwd.flash_attn_bwd", kw["direct_routes"])
        self.assertIn("attn_verify", dn["op_domains"])
        self.assertEqual(dn["op_domains"]["sublayer_l2"], "graph")

    def test_broken_or_missing_config_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_cfg_ssot_") as td:
            fake = Path(td) / "skill"
            fake.mkdir()
            errs_missing = validate_skill_configs(fake)
            self.assertTrue(any("CONFIG_SSOT_MISSING" in e for e in errs_missing), errs_missing)

            shutil.copytree(SKILL_DIR / "config", fake / "config")
            self.assertEqual(validate_skill_configs(fake), [])

            # Inject dangling KV codec reference -> must fail closed with CONFIG_SSOT_INVALID.
            codecs_p = fake / "config" / "codecs.toml"
            codecs_p.write_text(
                codecs_p.read_text(encoding="utf-8").replace('q8 = "q8"', 'q8 = "nonexistent_kv"', 1),
                encoding="utf-8",
            )
            errs_bad = validate_skill_configs(fake)
            self.assertTrue(any("CONFIG_SSOT_INVALID" in e for e in errs_bad), errs_bad)

            # Invalid candidate preset (threads=0) -> must fail closed with CONFIG_SSOT_INVALID.
            cn_p = fake / "config" / "cuda" / "candidates.toml"
            cn_orig = cn_p.read_text(encoding="utf-8")
            cn_p.write_text(cn_orig.replace("threads = 128", "threads = 0", 1), encoding="utf-8")
            errs_cn = validate_skill_configs(fake)
            self.assertTrue(any("candidates.toml" in e for e in errs_cn), errs_cn)
            cn_p.write_text(cn_orig, encoding="utf-8")

            # Missing rung_isa mode in rungs.toml [rung_isa_required_features] -> must fail closed.
            rg_p = fake / "config" / "cuda" / "rungs.toml"
            rg_orig = rg_p.read_text(encoding="utf-8")
            rg_p.write_text(rg_orig.replace('dp4a_4row = ["dp4a"]', 'dp4a_4row = ["unknown_isa_feat"]', 1), encoding="utf-8")
            errs_rg = validate_skill_configs(fake)
            self.assertTrue(any("rung_isa_required_features" in e for e in errs_rg), errs_rg)
            rg_p.write_text(rg_orig, encoding="utf-8")

            # Remove one rung from hw_pipe_model.toml -> must fail closed with CONFIG_SSOT_INVALID.
            hp_p = fake / "config" / "cuda" / "hw_pipe_model.toml"
            hp_orig = hp_p.read_text(encoding="utf-8")
            hp_p.write_text(hp_orig.replace("[pipes.r5_bw_rtx]", "[pipes.r5_renamed]", 1), encoding="utf-8")
            errs_hp = validate_skill_configs(fake)
            self.assertTrue(any("hw_pipe_model.toml" in e and "r5_bw_rtx" in e for e in errs_hp), errs_hp)
            hp_p.write_text(hp_orig, encoding="utf-8")

            # Unknown BMF codec in bundle_roles.toml -> must fail closed with CONFIG_SSOT_INVALID.
            br_p = fake / "config" / "bundle_roles.toml"
            br_orig = br_p.read_text(encoding="utf-8")
            br_p.write_text(br_orig.replace("bmf_nanoquant_0p5b", "bmf_nonexistent_codec", 1), encoding="utf-8")
            errs_br = validate_skill_configs(fake)
            self.assertTrue(any("bundle_roles.toml" in e and "bmf_nonexistent_codec" in e for e in errs_br), errs_br)
            br_p.write_text(br_orig, encoding="utf-8")

            # Corrupt TOML syntax -> must fail closed with CONFIG_SSOT_PARSE_ERROR.
            codecs_p.write_text("[[broken toml =\n", encoding="utf-8")
            errs_parse = validate_skill_configs(fake)
            self.assertTrue(any("CONFIG_SSOT_PARSE_ERROR" in e for e in errs_parse), errs_parse)

            # Remove one required file -> must fail closed.
            (fake / "config" / REQUIRED_CONFIG_FILES[0]).unlink()
            errs_rm = validate_skill_configs(fake)
            self.assertTrue(any("CONFIG_SSOT_MISSING" in e for e in errs_rm), errs_rm)

    def test_dangling_kernel_wiring_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_cfg_kw_") as td:
            fake = Path(td) / "skill"
            shutil.copytree(SKILL_DIR / "config", fake / "config")
            shutil.copytree(SKILL_DIR / "templates", fake / "templates")
            self.assertEqual(validate_skill_configs(fake), [])
            kw_p = fake / "config" / "cuda" / "kernel_wiring.toml"
            kw_p.write_text(
                kw_p.read_text(encoding="utf-8").replace(
                    '"vision_patch_embed"', '"nonexistent_section"', 1
                ),
                encoding="utf-8",
            )
            errs_sec = validate_skill_configs(fake)
            self.assertTrue(any("nonexistent_section" in e for e in errs_sec), errs_sec)

            # Dangling primitive in [op_primitive_sets] -> must fail closed with CONFIG_SSOT_INVALID.
            kw_orig = (SKILL_DIR / "config" / "cuda" / "kernel_wiring.toml").read_text(encoding="utf-8")
            kw_p.write_text(
                kw_orig.replace('"mma_imma_sm80"', '"nonexistent_prim_xyz"', 1),
                encoding="utf-8",
            )
            errs_pr = validate_skill_configs(fake)
            self.assertTrue(any("nonexistent_prim_xyz" in e for e in errs_pr), errs_pr)


if __name__ == "__main__":
    unittest.main()
