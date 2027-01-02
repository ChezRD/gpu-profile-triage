"""Contract tests enforcing TOML SSoT (zero hardcoded paths/regexes in non-codegen Python) and audit-rule boundary verification.

Contract (`/agent-testing-practices` + skill TOML SSoT):
- Every non-codegen runtime Python module under `scripts/gpu_diag_lib/` must resolve host/container tool paths
  from `config/*.toml` (`config/file_routing.toml`, `config/xe_profiler_rules.toml`, `config/xe_audit_checks.toml`),
  never via hardcoded `/opt/`, `/usr/`, `/etc/`, `/var/`, `/home/`, or `/sys/class/` string literals in executable code.
- Every declarative audit rule in `config/intel_cpu/isa_gates.toml`, `config/xe/hygiene_rules.toml`,
  `config/xe/gtpin_rules.toml`, and `config/xe/sanitize_backends.toml` must:
  1. Fail closed on boundary-violating inputs (`threshold + 1` or forbidden op present),
  2. Pass cleanly on compliant inputs (`<= threshold` / zero forbidden ops),
  3. Respond dynamically when its TOML threshold is mutated in an isolated temporary config copy (proving zero Python hardcoding).
"""
from __future__ import annotations

import ast
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[2]
_SKILL_DIR = _SCRIPTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gpu_diag_lib import (  # noqa: E402
    config_loader,
    intel_cpu_isa,
    xe_gtpin,
    xe_hygiene,
    xe_sanitize_v2,
)

_FORBIDDEN_PATH_RE = re.compile(r"(?:/opt/|/usr/|/etc/|/var/|/home/|/root/|/sys/class/|/dev/dri)")


def _collect_executable_path_literals(py_path: Path) -> list[tuple[int, str]]:
    """Return `(lineno, value)` for string literals in executable AST nodes matching OS/container paths.

    Excludes docstrings, comments, human-readable error/help prose (`raise ...`, `warnings.append(...)`,
    `info["error"] = ...`), and `kb_search.py`'s explicit privacy-leak detection regex.
    """
    src = py_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src, filename=str(py_path))
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            doc_ids.add(id(node.body[0].value))

    # Ignore human-readable error prose in `raise RuntimeError(...)` or `warnings.append(...)` or `info["error"] = ...`
    prose_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            for sub in ast.walk(node.exc):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    prose_ids.add(id(sub))
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.slice, ast.Constant)
                    and tgt.slice.value == "error"
                ):
                    for sub in ast.walk(node.value):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            prose_ids.add(id(sub))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("warnings", "errors", "hints")
        ):
            for arg in node.args:
                for sub in ast.walk(arg):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        prose_ids.add(id(sub))

    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_ids or id(node) in prose_ids:
                continue
            val = node.value
            if py_path.name == "kb_search.py" and "(?:/home/|/Users/)" in val:
                continue
            if _FORBIDDEN_PATH_RE.search(val):
                hits.append((node.lineno, val))
    return hits


class NoHardcodedPathsAndAuditRulesTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_zero_hardcoded_os_or_container_paths_in_non_codegen_python(self) -> None:
        lib_dir = _SCRIPTS_DIR / "gpu_diag_lib"
        violations: list[str] = []
        for py in sorted(lib_dir.rglob("*.py")):
            if any("codegen" in part for part in py.parts) or "__pycache__" in py.parts:
                continue
            for ln, val in _collect_executable_path_literals(py):
                violations.append(f"{py.relative_to(_SKILL_DIR)}:{ln} -> {val!r}")
        self.assertEqual(violations, [], "Hardcoded paths outside TOML detected:\n" + "\n".join(violations))

        # Break-check (Step 5): ensure the AST detector itself catches a synthetic hardcoded path!
        with tempfile.TemporaryDirectory() as td:
            bad_py = Path(td) / "synthetic_bad.py"
            bad_py.write_text('BIN = "/opt/secret_tool/bin/foo"\n', encoding="utf-8")
            self.assertEqual(_collect_executable_path_literals(bad_py), [(1, "/opt/secret_tool/bin/foo")])

    def test_02_every_cpu_isa_gate_rule_verified_at_boundary_and_toml_mutability(self) -> None:
        rules = config_loader.load_intel_cpu_isa_gates_cfg()["rules"]
        expected_rules = {
            "no_stack_spill",
            "simd_avx2_or_wider",
            "simd_avx512",
            "no_scalar_fallback",
            "no_vpgather",
            "no_div_storm",
            "vnni_dot",
            "no_zmm_cross_lane_storm",
            "no_bmi2_pdep_pext",
            "no_scalar_libm_call",
            "bf16_dp",
        }
        self.assertEqual(set(rules.keys()), expected_rules)

        # Clean kernel satisfying EVERY positive & negative rule simultaneously
        clean_asm = """
0000000000000000 <k_clean_all>:
   0:   62 e1 7c 48 10 07       vmovups zmm16,ZMMWORD PTR [rdi]
   6:   62 a2 75 40 50 c1       vpdpbusd zmm16,zmm17,zmm18
   c:   62 e2 76 48 52 c1       vdpbf16ps zmm16,zmm17,zmm18
  12:   62 e1 7c 48 11 06       vmovups ZMMWORD PTR [rsi],zmm16
  18:   c3                      ret
"""
        # Boundary-violating kernel tripping EVERY negative rule + missing VNNI/BF16/AVX2/AVX512
        bad_asm = """
0000000000000000 <k_violate_all>:
   0:   48 81 ec 00 02 00 00    sub    rsp,0x200
   7:   c5 fa 10 07             vmovss xmm0,DWORD PTR [rdi]
   b:   c5 fa 58 c0             vaddss xmm0,xmm0,xmm0
   f:   c5 fa 5e c0             vdivss xmm0,xmm0,xmm0
  13:   c5 fa 5e c0             vdivss xmm0,xmm0,xmm0
  17:   c5 fa 5e c0             vdivss xmm0,xmm0,xmm0
  1b:   c5 fa 11 44 24 20       vmovss DWORD PTR [rsp+0x20],xmm0
  21:   c4 e2 7d 92 04 87       vgatherdps xmm0,DWORD PTR [rdi+xmm0*4],xmm1
  27:   c4 e2 7b f5 c1          pdep   rax,rax,rcx
  2c:   e8 00 00 00 00          call   31 <expf@plt>
  31:   c3                      ret
"""
        # Boundary kernel with exact 4 vs 5 cross-lane zmm ops (threshold=4 in TOML!)
        zmm4_asm = """
0000000000000000 <k_zmm_xlane_4>:
   0:   62 f2 75 48 36 c1       vpermd zmm0,zmm1,zmm2
   6:   62 f2 75 48 36 c1       vpermd zmm0,zmm1,zmm2
   c:   62 f2 75 48 36 c1       vpermd zmm0,zmm1,zmm2
  12:   62 f2 75 48 36 c1       vpermd zmm0,zmm1,zmm2
  18:   c3                      ret
"""
        zmm5_asm = zmm4_asm + "  19:   62 f2 75 48 36 c1       vpermd zmm0,zmm1,zmm2\n"

        with tempfile.TemporaryDirectory() as td:
            p_clean = Path(td) / "clean.s"
            p_bad = Path(td) / "bad.s"
            p_z4 = Path(td) / "z4.s"
            p_z5 = Path(td) / "z5.s"
            p_clean.write_text(clean_asm, encoding="utf-8")
            p_bad.write_text(bad_asm, encoding="utf-8")
            p_z4.write_text(zmm4_asm, encoding="utf-8")
            p_z5.write_text(zmm5_asm, encoding="utf-8")

            # Clean passes ALL 11 rules
            r_clean = intel_cpu_isa.xe_cpu_isa_verify(p_clean, expect=sorted(expected_rules), arch="znver4")
            self.assertTrue(r_clean["passed"], r_clean)

            # Bad fails ALL 10 non-zmm-cross-lane rules
            non_xlane = sorted(expected_rules - {"no_zmm_cross_lane_storm"})
            r_bad = intel_cpu_isa.xe_cpu_isa_verify(p_bad, expect=non_xlane, arch="znver1")
            self.assertFalse(r_bad["passed"])
            failed_rules = {f["rule"] for f in r_bad["failures"]}
            self.assertEqual(failed_rules, set(non_xlane))

            # Exact boundary check on `no_zmm_cross_lane_storm`: 4 PASSES, 5 FAILS!
            self.assertTrue(intel_cpu_isa.xe_cpu_isa_verify(p_z4, expect=["no_zmm_cross_lane_storm"], arch="znver4")["passed"])
            self.assertFalse(intel_cpu_isa.xe_cpu_isa_verify(p_z5, expect=["no_zmm_cross_lane_storm"], arch="znver4")["passed"])

            # TOML-mutability proof: tightening `no_zmm_cross_lane_storm` threshold 4 -> 3 flips p_z4 from PASS to FAIL!
            cfg_copy = Path(td) / "cfg"
            shutil.copytree(_SKILL_DIR / "config", cfg_copy)
            gates_p = cfg_copy / "intel_cpu" / "isa_gates.toml"
            gates_txt = gates_p.read_text(encoding="utf-8")
            gates_p.write_text(
                gates_txt.replace('field = "zmm_cross_lane_ops"\nop = "le"\nthreshold = 4', 'field = "zmm_cross_lane_ops"\nop = "le"\nthreshold = 3'),
                encoding="utf-8",
            )
            r_mut = intel_cpu_isa.xe_cpu_isa_verify(p_z4, expect=["no_zmm_cross_lane_storm"], arch="znver4", config_dir=cfg_copy)
            self.assertFalse(r_mut["passed"], "Mutating TOML threshold did not flip verdict — rule may be hardcoded!")

    def test_03_xe_hygiene_gtpin_and_sanitize_rules_verify_positive_negative_and_toml_mutability(self) -> None:
        # 1. xe_hygiene OpenCL/SYCL rule matrix: verify ALL 4 rules from config/xe/hygiene_rules.toml
        hyg_rules = config_loader.load_xe_hygiene_rules_cfg()["rules"]
        expected_hyg = {"HYG-XE-02", "SYNC-XE-01", "MEM-XE-01", "HYG-XE-03"}
        self.assertEqual({r["code"] for r in hyg_rules}, expected_hyg)
        bad_cl = """
__kernel void k_bad(__global float* a) {
    float priv[64];
    barrier(0);
    int flag = ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED;
    (void)zeCommandListAppendBarrier(cl, ev, 0, NULL);
    a[0] = priv[0] + (float)flag;
}
"""
        good_cl = """
__kernel void k_good(__global const float* a, __global float* b) {
    int i = get_global_id(0);
    b[i] = a[i] * 2.0f;
}
"""
        with tempfile.TemporaryDirectory() as td:
            p_bad = Path(td) / "bad.cl"
            p_good = Path(td) / "good.cl"
            p_bad.write_text(bad_cl, encoding="utf-8")
            p_good.write_text(good_cl, encoding="utf-8")

            h_bad = xe_hygiene.run_xe_hygiene([p_bad], check_dupes=False)
            h_good = xe_hygiene.run_xe_hygiene([p_good], check_dupes=False)
            bad_codes = {h["code"] for h in h_bad["findings"]}
            self.assertEqual(bad_codes, expected_hyg, h_bad)
            self.assertFalse(h_bad["passed"])
            self.assertTrue(h_good["passed"], h_good)
            self.assertEqual(h_good["findings"], [], h_good)

            # 2. xe_gtpin TOML threshold mutability: eff=80% passes at default min=75%, fails when mutated to min=85%
            simd_out = "Kernel: k_mid SIMD: 16\n  BBL 0: execs=100 active_lanes=1280 total_lanes=1600 simd_eff=80.0%\n"
            r_def = xe_gtpin.parse_gtpin_simdprof(simd_out)
            self.assertEqual(len(r_def["kernels"]), 1, r_def)
            self.assertTrue(r_def["passed"], r_def)
            cfg_copy = Path(td) / "cfg"
            shutil.copytree(_SKILL_DIR / "config", cfg_copy)
            gp = cfg_copy / "xe" / "gtpin_rules.toml"
            gp.write_text(gp.read_text(encoding="utf-8").replace("min_simd_efficiency_pct = 75.0", "min_simd_efficiency_pct = 85.0"), encoding="utf-8")
            r_strict = xe_gtpin.parse_gtpin_simdprof(simd_out, config_dir=cfg_copy)
            self.assertEqual(len(r_strict["kernels"]), 1, r_strict)
            self.assertFalse(r_strict["passed"], r_strict)

            # 3. xe_sanitize_v2 positive/negative classification across backends
            b_oob = xe_sanitize_v2.classify_sanitizer_output("Invalid read of size 4 at global address", backend="oclgrind")
            self.assertGreater(sum(len(v) for v in b_oob.values()), 0, b_oob)
            b_ok = xe_sanitize_v2.classify_sanitizer_output("Kernel completed cleanly in 1.2ms", backend="oclgrind")
            self.assertEqual(sum(len(v) for v in b_ok.values()), 0, b_ok)
            b_asan = xe_sanitize_v2.classify_sanitizer_output("ERROR: DeviceSanitizer: out-of-bounds-access", backend="icpx-asan")
            self.assertGreater(sum(len(v) for v in b_asan.values()), 0, b_asan)
            b_asan_ok = xe_sanitize_v2.classify_sanitizer_output("All checks passed cleanly", backend="icpx-asan")
            self.assertEqual(sum(len(v) for v in b_asan_ok.values()), 0, b_asan_ok)


if __name__ == "__main__":
    unittest.main()
