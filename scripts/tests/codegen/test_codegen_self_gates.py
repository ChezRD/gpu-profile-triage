"""Contract tests for `gpu_diag.py codegen-lint` (`codegen_self_gates.py`), strictly separated from `kb-lint`."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ..helpers import run_diag


class CodegenSelfGatesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cg_self_gates_")
        self.td = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_codegen_lint_catches_plan_ids_proven_rejects_and_contract_gaps(self) -> None:
        fake_skill = self.td / "fake_cg_skill"
        (fake_skill / "templates" / "cuda").mkdir(parents=True)
        (fake_skill / "scripts" / "gpu_diag_lib").mkdir(parents=True)
        (fake_skill / "templates" / "cuda" / "arch_primitives.cuh").write_text("// clean\n", encoding="utf-8")

        ok = run_diag("codegen-lint", "--skill-dir", str(fake_skill))
        self.assertEqual(ok.returncode, 0, ok.stdout)

        # 1. Plan-ID leaks in templates & scripts/gpu_diag_lib
        bad_stem_tok = "t18" + "_2"
        bad_hdr = fake_skill / "templates" / "cuda" / f"skel_attn_{bad_stem_tok}.cuh"
        bad_hdr.write_text("// clean body\n", encoding="utf-8")
        r_fn = run_diag("codegen-lint", "--skill-dir", str(fake_skill), check=False)
        self.assertEqual(r_fn.returncode, 1, r_fn.stdout)
        self.assertIn("PLAN_ID_LEAK", r_fn.stdout)
        bad_hdr.unlink()

        for bad_line in (
            "// " + "T18" + ".2 attention parity\n",
            "// @section:begin attn_" + bad_stem_tok + "_vskip\n",
            "// " + "BUG-P0" + "-5 workaround\n",
            "// " + "STEP" + "18 contract\n",
            "// " + "\xa7" + "18 invariant\n",
        ):
            clean_hdr = fake_skill / "templates" / "cuda" / "skel_attn_verify_prefill.cuh"
            clean_hdr.write_text(bad_line, encoding="utf-8")
            r_ct = run_diag("codegen-lint", "--skill-dir", str(fake_skill), check=False)
            self.assertEqual(r_ct.returncode, 1, f"codegen-lint missed `{bad_line.strip()}`: {r_ct.stdout}")
            self.assertIn("PLAN_ID_LEAK", r_ct.stdout)
            clean_hdr.unlink()

        bad_py = fake_skill / "scripts" / "gpu_diag_lib" / "sample_mod.py"
        bad_py.write_text('TAG = "' + "T18" + '.4"\n', encoding="utf-8")
        r_py = run_diag("codegen-lint", "--skill-dir", str(fake_skill), check=False)
        self.assertEqual(r_py.returncode, 1, r_py.stdout)
        self.assertIn("PLAN_ID_LEAK", r_py.stdout)
        bad_py.unlink()

        # 2. PROVEN_REJECT_DEFAULT & DANGLING_ABI_* gates
        bad_cb = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_bundle.py"
        bad_cb.write_text(
            '_RUNG_ANCHOR_ISA: dict[str, str] = {"r0": "dp4a_4row", "r2": "bmma"}\n'
            'spec = {"op": "attn_decode", "fast_exp": "cody_waite"}\n',
            encoding="utf-8",
        )
        bad_at = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_autotune.py"
        bad_at.write_text("eff_sm = sm_count if sm_count else 34\n", encoding="utf-8")
        bad_reg = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_codec_registry.py"
        bad_reg.write_text(
            'def render_cg_ring_abi_h() -> str:\n'
            '    return """typedef struct CgDeadSlot { uint64_t orphan_dev_ptr; } CgDeadSlot;\n'
            '    enum { CG_CMD_DEAD_OP = 9 };"""\n',
            encoding="utf-8",
        )
        r_as = run_diag("codegen-lint", "--skill-dir", str(fake_skill), check=False)
        self.assertEqual(r_as.returncode, 1, r_as.stdout)
        self.assertIn("PROVEN_REJECT_DEFAULT", r_as.stdout)
        self.assertIn("DANGLING_ABI_STRUCT", r_as.stdout)
        self.assertIn("DANGLING_ABI_ENUM", r_as.stdout)
        bad_cb.unlink()
        bad_at.unlink()
        bad_reg.unlink()

        # 3. AST/contract gates + INLINE_TEMPLATE_IN_PY
        bad_crb = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_regime_basis.py"
        bad_crb.write_text(
            "def score_offline_candidate(**kw):\n    return (0,)\n"
            "def infer_required_isa_features(*, op, quant, sm_num, engine=''):\n    return ['cp_async']\n",
            encoding="utf-8",
        )
        ver_dir = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_tool_parts"
        ver_dir.mkdir(parents=True, exist_ok=True)
        bad_ver = ver_dir / "verify.py"
        bad_ver.write_text(
            'TAG = "SKIP_ATOM_FENCE"\n'
            'sync_summary["skipped"] = "compile_error"\n',
            encoding="utf-8",
        )
        bad_cb.write_text(
            'def plan_fusion_bundle():\n'
            '    return [{"role": "attn_verify", "op": "attn_verify", "quant": "k5v5_verify", "sm": sm_norm}]\n',
            encoding="utf-8",
        )
        bad_diag = fake_skill / "scripts" / "gpu_diag.py"
        bad_diag.write_text(
            "def _cmd_codegen(args):\n"
            "    if args.rungs is not None:\n"
            "        return emit_multirung_bundle(op=args.op)\n",
            encoding="utf-8",
        )
        bad_api = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_bundle_api.py"
        bad_api.write_text('SRC = "if (out_has_tc) *out_has_tc = (sm_num >= 70) ? 1 : 0;"\n', encoding="utf-8")
        bad_cuh = fake_skill / "templates" / "cuda" / "skel_dummy_noop.cuh"
        bad_cuh.write_text(
            "if (head_dim <= 0 || head_dim > 128) { return; }\n"
            "int tid = blockIdx.x * blockDim.x + threadIdx.x;\n",
            encoding="utf-8",
        )
        (fake_skill / "templates" / "cuda" / "arch_primitives.cuh").write_text(
            "// @prim:begin orphan_dead_prim\n__device__ void f() {}\n// @prim:end orphan_dead_prim\n",
            encoding="utf-8",
        )
        bad_arch_py = fake_skill / "scripts" / "gpu_diag_lib" / "bad_arch_mod.py"
        bad_arch_py.write_text('CMD = ["-arch=sm_90a"]\n', encoding="utf-8")
        bad_test_dir = fake_skill / "scripts" / "tests"
        bad_test_dir.mkdir(parents=True, exist_ok=True)
        bad_test_py = bad_test_dir / "test_plan_name.py"
        bad_test_py.write_text("def test_01_" + "t17" + "_6_bad_name(): pass\n", encoding="utf-8")
        bad_mono_py = fake_skill / "scripts" / "gpu_diag_lib" / "bad_monolith.py"
        bad_mono_py.write_text("X = 1\n" * 1505, encoding="utf-8")
        bad_inline_py = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_demo_blob.py"
        bad_inline_py.write_text(
            'SRC = """\n#include <stdint.h>\n' + ("int32_t x = 0;\n" * 30) + '"""\n',
            encoding="utf-8",
        )
        dup_body = (
            "__device__ __forceinline__ int dup_calc(int a, int b, int c, int d) {\n"
            "    int r0 = a * 3 + b * 5 + c * 7 + d * 11;\n"
            "    int r1 = (r0 ^ (a << 3)) + (b * c - d);\n"
            "    int r2 = (r1 ^ (b << 5)) + (c * d - a);\n"
            "    int r3 = (r2 ^ (c << 7)) + (d * a - b);\n"
            "    int r4 = (r3 ^ (d << 9)) + (r0 + r1 + r2);\n"
            "    int r5 = (r4 ^ (r1 << 2)) + (r2 ^ r3);\n"
            "    return r0 + r1 + r2 + r3 + r4 + r5;\n"
            "}\n"
        )
        bad_dup_a = fake_skill / "templates" / "cuda" / "skel_dup_a.cuh"
        bad_dup_b = fake_skill / "templates" / "cuda" / "skel_dup_b.cuh"
        bad_dup_a.write_text(dup_body, encoding="utf-8")
        bad_dup_b.write_text(dup_body, encoding="utf-8")
        # 4. Canonical naming self-gates (bench auto-dump, numeric wrapper sections, @@P0@@, hybrid structs, Pol, workflow tests/files)
        (fake_skill / "templates" / "bench").mkdir(parents=True, exist_ok=True)
        bad_bench_dump = fake_skill / "templates" / "bench" / "gemv__bench_gemv_0.cu.tmpl"
        bad_bench_dump.write_text("// auto-dumped\n", encoding="utf-8")
        bad_wf_file = fake_skill / "templates" / "bench" / "bench_phase3_demo.cu.tmpl"
        bad_wf_file.write_text("// phase leak\n", encoding="utf-8")
        (fake_skill / "templates" / "runtime").mkdir(parents=True, exist_ok=True)
        bad_wrap = fake_skill / "templates" / "runtime" / "wrappers_demo.cu.tmpl"
        bad_wrap.write_text("// @tmpl:begin wcore_00\n// @@P0@@\n// @tmpl:end wcore_00\n", encoding="utf-8")
        bad_cuda_nm = fake_skill / "templates" / "cuda" / "skel_naming_bad.cuh"
        bad_cuda_nm.write_text(
            "struct AttnScale_f16 { static constexpr int kBits = 16; };\n"
            "template <typename Pol> __device__ void f_bad() {}\n"
            "// timer stub\n",
            encoding="utf-8",
        )
        bad_test_wf = bad_test_dir / "test_workflow_name.py"
        bad_test_wf.write_text(
            'def test_01_phase2_dummy():\n    return ["-arch=sm_89"]\n',
            encoding="utf-8",
        )

        r_cg = run_diag("codegen-lint", "--full", "--skill-dir", str(fake_skill), check=False)
        self.assertEqual(r_cg.returncode, 1, r_cg.stdout)
        for code in (
            "DEAD_CONTRACT_HELPER",
            "STALE_FAIAL_SKIP",
            "BUNDLE_TRAIT_ROUTING_GAP",
            "ISA_FEATURE_TAG_GAP",
            "MULTIRUNG_CLI_DROPPED_FLAG",
            "HARDCODED_TU116_TC",
            "SILENT_DIM_NOOP_RETURN",
            "RUNTIME_BLOCKDIM_IN_TEMPLATE",
            "DEAD_PRIMITIVE_BLOCK",
            "RAW_NVCC_ARCH_FLAG",
            "PLAN_ID_TEST_NAME",
            "MONOLITH_PY_FILE",
            "INLINE_TEMPLATE_IN_PY",
            "TEMPLATE_CODE_DUPLICATION",
            "NAMING_WORKFLOW_FILENAME",
            "NAMING_BENCH_AUTODUMP",
            "NAMING_WRAPPER_NUMERIC_SECTION",
            "NAMING_WRAPPER_POS_PLACEHOLDER",
            "NAMING_CUDA_HYBRID_STRUCT",
            "NAMING_CUDA_POLICY_ABBREV",
            "NAMING_TEST_WORKFLOW_ID",
            "TEMPLATE_BYPASS_OR_STUB",
            "VERIFY_SILENT_BYPASS",
            "RAW_NVCC_ARCH_IN_TESTS",
        ):
            self.assertIn(code, r_cg.stdout, f"codegen-lint missed `{code}`:\n{r_cg.stdout}")

        (fake_skill / "templates" / "cuda" / "arch_primitives.cuh").write_text("// clean\n", encoding="utf-8")
        for tmp_p in (
            bad_crb, bad_ver, bad_cb, bad_diag, bad_api, bad_cuh,
            bad_arch_py, bad_test_py, bad_mono_py, bad_inline_py,
            bad_dup_a, bad_dup_b, bad_bench_dump, bad_wf_file,
            bad_wrap, bad_cuda_nm, bad_test_wf,
        ):
            tmp_p.unlink()

        ok_final = run_diag("codegen-lint", "--skill-dir", str(fake_skill))
        self.assertEqual(ok_final.returncode, 0, ok_final.stdout)

    def test_codegen_lint_blocks_hardcoded_candidates_primitives_sections_in_python(self) -> None:
        fake_skill = self.td / "fake_ssot_hardcode"
        (fake_skill / "templates" / "cuda").mkdir(parents=True)
        (fake_skill / "scripts" / "gpu_diag_lib" / "codegen_policy_parts").mkdir(parents=True)
        (fake_skill / "scripts" / "gpu_diag_lib" / "codegen_tool_parts").mkdir(parents=True)
        (fake_skill / "templates" / "cuda" / "arch_primitives.cuh").write_text(
            "// @prim:begin demo_prim_a\n__device__ void p_a() {}\n// @prim:end demo_prim_a\n",
            encoding="utf-8",
        )
        (fake_skill / "templates" / "cuda" / "skel_demo.cuh").write_text(
            "// @section:begin demo_sec_a\n__device__ void s_a() {}\n// @section:end demo_sec_a\n",
            encoding="utf-8",
        )
        bad_cand = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_policy_parts" / "candidates_ops.py"
        bad_cand.write_text(
            'def build():\n    return [{"name": "x", "threads": 128, "max_regs": 64, "min_ctas": 2}]\n',
            encoding="utf-8",
        )
        bad_prim = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_tool_parts" / "primitives.py"
        bad_prim.write_text('def pick():\n    return ["demo_prim_a"]\n', encoding="utf-8")
        bad_sec = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_tool_parts" / "sections.py"
        bad_sec.write_text('def pick():\n    return [("skel_demo.cuh", "demo_sec_a")]\n', encoding="utf-8")
        bad_isa = fake_skill / "scripts" / "gpu_diag_lib" / "codegen_regime_basis.py"
        bad_isa.write_text('def f():\n    isa_map = {"dp4a_4row": ["dp4a"]}\n    return isa_map\n', encoding="utf-8")

        r_bad = run_diag("codegen-lint", "--full", "--skill-dir", str(fake_skill), check=False)
        self.assertEqual(r_bad.returncode, 1, r_bad.stdout)
        self.assertIn("CONFIG_SSOT_HARDCODE_REGRESSION", r_bad.stdout)
        for fname in ("candidates_ops.py", "primitives.py", "sections.py", "codegen_regime_basis.py"):
            self.assertIn(fname, r_bad.stdout, f"missed hardcode regression for {fname}:\n{r_bad.stdout}")


if __name__ == "__main__":
    unittest.main()
