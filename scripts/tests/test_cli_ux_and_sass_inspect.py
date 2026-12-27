"""Contract-driven behavioral tests for CLI aliases, sass-inspect, ncu/sanitize flags, Faial shims, and agy_triage_guard.

Follows agent-testing-practices:
- Tests public CLI / module / stdin-stdout hook contracts (never private helpers).
- Covers happy paths, boundaries (0, 1, multi-launch, missing keys, -- separator), and fail-closed error contracts.
- Mocks only external OS binary boundaries (`ncu`, `compute-sanitizer`); uses live `nvcc`/`cuobjdump`/Docker Faial when present.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from tests.helpers import (
    DIAG,
    SCRIPTS_DIR,
    GpuDiagTestCase,
    _detect_local_gpu_arch,
    _docker_daemon_ok,
    _has_cuobjdump_backend,
    run_diag,
)

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

GUARD_PY = SCRIPTS_DIR / "agy_triage_guard.py"


SAMPLE_RESOURCE_USAGE = """\
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[2]:64
 Function _Z11k_test_immaPKaPa:
  REG:64 STACK:0 SHARED:4096 LOCAL:0 CONSTANT[0]:360 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z13k_test_helperPf:
  REG:32 STACK:16 SHARED:0 LOCAL:0 CONSTANT[0]:328 TEXTURE:0 SURFACE:0 SAMPLER:0
"""

SAMPLE_SASS = """\
\tcode for sm_89
\t\tFunction : _Z11k_test_immaPKaPa
\t.headerflags\t@"EF_CUDA_TEXMODE_UNIFIED"
\t/*0000*/                   LDG.E.128 R4, [R2.64] ;
\t/*0010*/                   STS.128 [R8], R4 ;
\t/*0020*/                   BAR.SYNC 0x0 ;
\t/*0030*/                   LDSM.16.M88.4 R12, [R8] ;
\t/*0040*/                   IMMA.16832.S8.S8 R16, R12, R20, R16 ;
\t/*0050*/                   IMMA.16832.S8.S8 R20, R12, R24, R20 ;
\t/*0060*/                   MUFU.EX2 R28, R28 ;
\t/*0070*/                   STG.E.128 [R6.64], R16 ;
\t/*0080*/                   EXIT ;
\t\t..........

\t\tFunction : _Z13k_test_helperPf
\t.headerflags\t@"EF_CUDA_TEXMODE_UNIFIED"
\t/*0000*/                   STL [R1], R4 ;
\t/*0010*/                   SHFL.BFLY PT, R4, R4, 0x10, 0x1f ;
\t/*0020*/                   LDL R4, [R1] ;
\t/*0030*/                   CCTL.IVALL ;
\t/*0040*/                   EXIT ;
\t\t..........
"""


def _invoke_guard(payload: dict) -> dict:
    """Invoke `agy_triage_guard.py` via its documented stdin/stdout protojson contract."""
    res = subprocess.run(
        [sys.executable, str(GUARD_PY)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if res.returncode != 0:
        raise AssertionError(f"agy_triage_guard.py exited {res.returncode}: {res.stderr}")
    return json.loads(res.stdout.strip())


def _write_transcript_cmd_output(transcript_path: Path, step_idx: int, output_text: str) -> None:
    """Write a minimal Antigravity transcript JSONL record (`step_index` + `content`) read by `agy_triage_guard.py`."""
    rec = {
        "step_index": step_idx,
        "type": "RUN_COMMAND",
        "content": output_text,
    }
    with transcript_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


class TestCliAliasesAndContracts(GpuDiagTestCase):
    """Contract: SKILL.md CLI cheat-sheet & cli_parser.py flag aliases."""

    def test_recipes_limit_id_show_full_and_unknown_id_fails_closed(self) -> None:
        r_lim1 = run_diag("recipes", "--search", "imma", "--limit", "1", "--json")
        d1 = json.loads(r_lim1.stdout)
        self.assertEqual(d1["kind"], "recipes")
        self.assertEqual(len(d1["recipes"]), 1)

        r_lim3 = run_diag("recipes", "--search", "imma", "--limit", "3", "--json")
        d3 = json.loads(r_lim3.stdout)
        self.assertEqual(len(d3["recipes"]), 3)
        slug = d3["recipes"][0]["id"]

        r_id = run_diag("recipes", "--id", slug, "--json")
        d_id = json.loads(r_id.stdout)
        self.assertEqual(d_id["kind"], "recipe_docs")
        self.assertEqual(d_id["count"], 1)
        self.assertEqual(d_id["recipes"][0]["id"], slug)
        self.assertGreater(len(d_id["recipes"][0]["content"]), 50)

        r_show = run_diag("recipes", "--show", slug, "--full")
        self.assertIn(f"=== {slug}", r_show.stdout)

        # Boundary / error contract: unknown recipe id must fail closed (non-zero exit)
        r_bad = run_diag("recipes", "--id", "nonexistent-recipe-slug-xyz-999", check=False)
        self.assertNotEqual(r_bad.returncode, 0)

    def test_help_does_not_contain_stale_recipe_count(self) -> None:
        res = run_diag("--help")
        self.assertNotIn("366-recipe", res.stdout)
        self.assertIn("sass-inspect", res.stdout)

    def test_audit_src_alias_detects_real_pure_int_violation_and_passes_clean_code(self) -> None:
        clean_cu = self.td / "clean.cu"
        clean_cu.write_text("__global__ void k_ok(int* x) { x[threadIdx.x] = 1; }\n", encoding="utf-8")
        out_ok = self.td / "audit_ok.json"
        r_ok = run_diag("audit", "--src", str(clean_cu), "--strict-int", "--out", str(out_ok))
        self.assertEqual(r_ok.returncode, 0)
        self.assertTrue(json.loads(out_ok.read_text(encoding="utf-8"))["pure_int_gate_passed"])

        bad_cu = self.td / "bad.cu"
        bad_cu.write_text(
            "__global__ void k_bad(int* x) {\n"
            "  __shared__ __half tile[64][64];\n"
            "  x[threadIdx.x] = (int)tile[0][threadIdx.x];\n"
            "}\n",
            encoding="utf-8",
        )
        r_bad = run_diag("audit", "--src", str(bad_cu), "--strict-int", check=False)
        self.assertEqual(r_bad.returncode, 1)

    def test_sanitize_launch_timeout_reaches_boundary_and_timeout_fails_closed(self) -> None:
        # Contract: SKILL.md `sanitize --launch-timeout N` forwards `--launch-timeout=N` to compute-sanitizer
        from gpu_diag_lib.sanitize_tool import run_sanitize

        seen_cmds: list[list[str]] = []

        def _fake_ok(argv: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, stdout="========= ERROR SUMMARY: 0 errors\n", stderr="")

        with mock.patch("gpu_diag_lib.sanitize_tool.find_nvidia_bin", return_value="/usr/bin/compute-sanitizer"), \
             mock.patch("gpu_diag_lib.sanitize_tool.run_cmd", side_effect=_fake_ok):
            rep = run_sanitize(
                ["/bin/true"],
                tools=["memcheck", "synccheck"],
                launch_timeout=12,
                timeout_secs=35,
                use_gpu_lock=False,
            )
        self.assertTrue(rep["passed"])
        self.assertEqual(len(seen_cmds), 2)
        for cmd in seen_cmds:
            self.assertIn("--launch-timeout=12", cmd)

        # Boundary: TimeoutExpired fails closed with exit_code=124 and timed_out=True
        def _fake_timeout(argv: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(argv, timeout, output="stuck kernel", stderr="")

        with mock.patch("gpu_diag_lib.sanitize_tool.find_nvidia_bin", return_value="/usr/bin/compute-sanitizer"), \
             mock.patch("gpu_diag_lib.sanitize_tool.run_cmd", side_effect=_fake_timeout):
            rep_to = run_sanitize(
                ["/bin/true"],
                tools=["memcheck"],
                launch_timeout=5,
                timeout_secs=10,
                use_gpu_lock=False,
            )
        self.assertFalse(rep_to["passed"])
        self.assertTrue(rep_to["tools"]["memcheck"]["timed_out"])
        self.assertEqual(rep_to["tools"]["memcheck"]["exit_code"], 124)

    def test_ncu_capture_single_and_batch_forward_flags_and_preserve_target_args_after_separator(self) -> None:
        # Contract: SKILL.md `ncu-capture` forwards --launch-skip-before-match, --target-processes,
        # and repeatable --extra/--extra-ncu-arg in BOTH single-kernel and multi-kernel batch modes,
        # without mutating target args after `--`.
        from gpu_diag_lib.capture import capture_ncu_batch
        from gpu_diag_lib.cli_parser import build_arg_parser
        from gpu_diag_lib.ncu_analyzer import capture_ncu

        ap = build_arg_parser()
        args = ap.parse_args([
            "ncu-capture", "-o", str(self.td / "batch"),
            "-k", "k_alpha", "-k", "k_beta",
            "--launch-skip-before-match", "5",
            "--target-processes", "all",
            "--extra-ncu-arg=--replay-mode=application",
            "--extra", "--cache-control=none",
            "--", "/bin/app", "--extra", "--user-flag",
        ])
        self.assertEqual(args.launch_skip_before_match, 5)
        self.assertEqual(args.target_processes, "all")
        self.assertEqual(args.extra_ncu_args, ["--replay-mode=application", "--cache-control=none"])
        # Critical boundary: `--extra --user-flag` after `--` belongs to target_cmd verbatim!
        self.assertEqual(args.target_cmd, ["--", "/bin/app", "--extra", "--user-flag"])

        seen_argvs: list[list[str]] = []

        def _fake_ncu(argv: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
            seen_argvs.append(list(argv))
            out_base = argv[argv.index("-o") + 1]
            rep_file = Path(out_base + ".ncu-repz")
            rep_file.parent.mkdir(parents=True, exist_ok=True)
            rep_file.write_bytes(b"fake")
            return subprocess.CompletedProcess(argv, 0, stdout=f"==PROF== Report: {rep_file}\n", stderr="")

        with mock.patch("gpu_diag_lib.ncu_analyzer.find_nvidia_bin", return_value="/usr/bin/ncu"), \
             mock.patch("gpu_diag_lib.ncu_analyzer.run_cmd", side_effect=_fake_ncu):
            # Batch (2 kernels) exercises the multi-kernel loop in capture_ncu_batch
            batch_res = capture_ncu_batch(
                self.td / "batch_out",
                ["k_alpha", "k_beta"],
                ["/bin/app", "--extra", "--user-flag"],
                capture_single_fn=capture_ncu,
                analyze_ncu_fn=lambda paths: {"kind": "ncu", "kernels": []},
                launch_skip_before_match=5,
                target_processes="all",
                extra_ncu_args=["--replay-mode=application", "--cache-control=none"],
                no_sudo=True,
                use_gpu_lock=False,
            )
            # Single kernel exercises the single-kernel branch in capture_ncu_batch
            single_res = capture_ncu_batch(
                self.td / "single_out",
                ["k_only"],
                ["/bin/app"],
                capture_single_fn=capture_ncu,
                analyze_ncu_fn=lambda paths: {"kind": "ncu", "kernels": []},
                launch_skip_before_match=3,
                target_processes="application-only",
                extra_ncu_args=["--cache-control=all"],
                no_sudo=True,
                use_gpu_lock=False,
            )

        self.assertEqual(len(batch_res["captures"]), 2)
        self.assertEqual(single_res["kernel_spec"], "k_only")
        self.assertTrue(Path(single_res["report_path"]).is_file())
        self.assertEqual(len(seen_argvs), 3)
        for argv in seen_argvs[:2]:
            self.assertIn("--launch-skip-before-match", argv)
            self.assertEqual(argv[argv.index("--launch-skip-before-match") + 1], "5")
            self.assertIn("--target-processes", argv)
            self.assertEqual(argv[argv.index("--target-processes") + 1], "all")
            self.assertIn("--replay-mode=application", argv)
            self.assertIn("--cache-control=none", argv)
        self.assertEqual(seen_argvs[2][seen_argvs[2].index("--launch-skip-before-match") + 1], "3")
        self.assertEqual(seen_argvs[2][seen_argvs[2].index("--target-processes") + 1], "application-only")
        self.assertIn("--cache-control=all", seen_argvs[2])

    def test_show_json_fields_handles_nested_list_index_missing_and_nonexistent_file(self) -> None:
        rep = self.td / "diag_ncu.json"
        rep.write_text(json.dumps({
            "kind": "ncu",
            "kernel_count": 2,
            "kernels": [
                {"name": "k_first", "duration_us": 12.5},
                {"name": "k_second", "duration_us": 44.0},
            ],
        }), encoding="utf-8")

        res = run_diag(
            "show", str(rep), "--json", "--fields",
            "kernel_count,kernels.0.name,kernels.1.duration_us,kernels.9.name,missing.path",
        )
        proj = json.loads(res.stdout)
        self.assertEqual(proj, {
            "kernel_count": 2,
            "kernels.0.name": "k_first",
            "kernels.1.duration_us": 44.0,
            "kernels.9.name": None,
            "missing.path": None,
        })

        # Boundary: full JSON dump without --fields
        res_full = run_diag("show", str(rep), "--summary-json")
        self.assertEqual(json.loads(res_full.stdout)["kernel_count"], 2)

        # Error contract: nonexistent file fails closed
        res_bad = run_diag("show", str(self.td / "does_not_exist.json"), "--json", check=False)
        self.assertNotEqual(res_bad.returncode, 0)


class TestSassInspectContract(GpuDiagTestCase):
    """Contract: SKILL.md `sass-inspect` resource table, opcode histogram, grep+context, and fail-closed errors."""

    def test_inspect_sass_parses_resources_opcodes_context_and_resources_only(self) -> None:
        from gpu_diag_lib.sass_verify import inspect_sass_binary

        rep = inspect_sass_binary(
            self.td / "fake.bin",
            kernel_regex="k_test_imma",
            grep_regex="IMMA|MUFU",
            context_lines=1,
            sass_text_override=SAMPLE_SASS,
            resource_text_override=SAMPLE_RESOURCE_USAGE,
        )
        self.assertEqual(rep["kind"], "sass_inspect")
        self.assertEqual(rep["matched_function_count"], 1)
        fn = rep["functions"][0]
        self.assertEqual(fn["regs"], 64)
        self.assertEqual(fn["stack_bytes"], 0)
        self.assertEqual(fn["smem_bytes"], 4096)
        self.assertEqual(fn["insn_count"], 9)
        self.assertEqual(fn["opcodes"]["IMMA"], 2)
        self.assertEqual(fn["opcodes"]["MUFU"], 1)
        self.assertEqual(fn["opcodes"]["LDG"], 1)
        self.assertEqual(fn["opcodes"]["STS"], 1)
        self.assertEqual(fn["opcodes"]["LDSM"], 1)
        self.assertEqual(fn["opcodes"]["BAR"], 1)
        self.assertEqual(fn["opcodes"]["STL"], 0)

        # Verify context=1 includes line before IMMA (LDSM) and line after MUFU (STG), with exact is_match flags
        matched_lines = [m for m in fn["grep_matches"] if m["is_match"]]
        context_lines = [m for m in fn["grep_matches"] if not m["is_match"]]
        self.assertEqual(len(matched_lines), 3)
        self.assertTrue(any("LDSM.16.M88.4" in m["line"] for m in context_lines))
        self.assertTrue(any("STG.E.128" in m["line"] for m in context_lines))

        # Boundary: context=0 returns strictly matched lines only
        rep_ctx0 = inspect_sass_binary(
            self.td / "fake.bin",
            kernel_regex="k_test_helper",
            grep_regex="CCTL",
            context_lines=0,
            sass_text_override=SAMPLE_SASS,
            resource_text_override=SAMPLE_RESOURCE_USAGE,
        )
        self.assertEqual(len(rep_ctx0["functions"][0]["grep_matches"]), 1)
        self.assertTrue(rep_ctx0["functions"][0]["grep_matches"][0]["is_match"])
        self.assertEqual(rep_ctx0["functions"][0]["stack_bytes"], 16)
        self.assertEqual(rep_ctx0["functions"][0]["opcodes"]["STL"], 1)
        self.assertEqual(rep_ctx0["functions"][0]["opcodes"]["LDL"], 1)

        # Boundary: resources_only without SASS dump
        rep_ro = inspect_sass_binary(
            self.td / "fake.bin",
            kernel_regex="k_test_helper",
            resources_only=True,
            resource_text_override=SAMPLE_RESOURCE_USAGE,
        )
        self.assertTrue(rep_ro["resources_only"])
        self.assertEqual(rep_ro["matched_function_count"], 1)
        self.assertEqual(rep_ro["functions"][0]["regs"], 32)
        self.assertEqual(rep_ro["functions"][0]["stack_bytes"], 16)

    def test_inspect_sass_fails_closed_on_missing_binary_empty_sass_and_zero_matches(self) -> None:
        from gpu_diag_lib.sass_verify import inspect_sass_binary

        with self.assertRaises(RuntimeError) as ctx_miss:
            inspect_sass_binary(self.td / "no_such_binary.cubin")
        self.assertIn("not found", str(ctx_miss.exception))

        with self.assertRaises(RuntimeError) as ctx_empty:
            inspect_sass_binary(self.td / "fake.bin", sass_text_override="Fatbin elf code:\n", resource_text_override="")
        self.assertIn("No SASS functions", str(ctx_empty.exception))

        with self.assertRaises(RuntimeError) as ctx_zero:
            inspect_sass_binary(
                self.td / "fake.bin",
                kernel_regex="nonexistent_kernel_xyz",
                sass_text_override=SAMPLE_SASS,
                resource_text_override=SAMPLE_RESOURCE_USAGE,
            )
        self.assertIn("matched 0", str(ctx_zero.exception))

    @unittest.skipUnless(shutil.which("nvcc") and _has_cuobjdump_backend(), "nvcc + cuobjdump required for live SASS E2E")
    def test_sass_inspect_cli_e2e_on_real_compiled_cuda_binary_and_show(self) -> None:
        arch = _detect_local_gpu_arch() or "sm_89"
        cu = self.td / "mini_sass.cu"
        exe = self.td / "mini_sass"
        cu.write_text(
            "__global__ void k_mini_add(const float* a, const float* b, float* c) {\n"
            "  int i = threadIdx.x;\n"
            "  c[i] = __expf(a[i]) + b[i];\n"
            "}\n"
            "int main() { return 0; }\n",
            encoding="utf-8",
        )
        comp = subprocess.run(["nvcc", "-O3", f"-arch={arch}", str(cu), "-o", str(exe)], capture_output=True, text=True)
        self.assertEqual(comp.returncode, 0, msg=comp.stderr)

        out_json = self.td / "sass_inspect.json"
        res = run_diag("sass-inspect", str(exe), "--kernel", "k_mini_add", "--grep", "MUFU", "--context", "1", "--out", str(out_json))
        self.assertIn("k_mini_add", res.stdout)
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(doc["kind"], "sass_inspect")
        self.assertEqual(doc["matched_function_count"], 1)
        fn = doc["functions"][0]
        self.assertGreater(fn["regs"], 0)
        self.assertEqual(fn["stack_bytes"], 0)
        self.assertGreaterEqual(fn["opcodes"]["MUFU"], 1)
        self.assertGreaterEqual(len(fn["grep_matches"]), 1)

        # Round-trip through `show` (both human view and `--json --fields`)
        sh_txt = run_diag("show", str(out_json))
        self.assertIn("SASS Inspect:", sh_txt.stdout)
        sh_proj = run_diag("show", str(out_json), "--json", "--fields", "matched_function_count,functions.0.stack_bytes")
        self.assertEqual(json.loads(sh_proj.stdout), {"matched_function_count": 1, "functions.0.stack_bytes": 0})


class TestNcuRawMetricsContract(GpuDiagTestCase):
    """Contract: SKILL.md `ncu --raw-metrics` extracts matching counters across details/raw CSV formats & multi-launch medians."""

    def test_ncu_raw_metrics_wide_csv_median_and_zero_match_boundary(self) -> None:
        csv_p = self.td / "ncu_wide.csv"
        # Wide `--page raw --csv` format with units row and 3 launches of the same kernel
        csv_p.write_text(
            '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size",'
            '"gpu__time_duration.sum","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","smsp__sass_inst_executed_op_shared_ld.sum"\n'
            '"","","","","","","","","","us","",""\n'
            '"0","1","app","h","k_demo(float*)","1","7","(128, 1, 1)","(34, 1, 1)","10.0","100","8000"\n'
            '"1","1","app","h","k_demo(float*)","1","7","(128, 1, 1)","(34, 1, 1)","20.0","250","9000"\n'
            '"2","1","app","h","k_demo(float*)","1","7","(128, 1, 1)","(34, 1, 1)","30.0","900","9500"\n',
            encoding="utf-8",
        )
        out_json = self.td / "ncu_out.json"
        res = run_diag("ncu", str(csv_p), "--raw-metrics", "bank_conflicts,shared_ld", "--out", str(out_json))
        self.assertIn("raw_metrics:", res.stdout)
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(len(doc["kernels"]), 1)
        rm = doc["kernels"][0]["raw_metrics"]
        # Median across [100, 250, 900] == 250; [8000, 9000, 9500] == 9000
        self.assertEqual(rm["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"], 250.0)
        self.assertEqual(rm["smsp__sass_inst_executed_op_shared_ld.sum"], 9000.0)
        self.assertNotIn("gpu__time_duration.sum", rm)

        # Boundary: 0-match regex yields empty raw_metrics dict without crashing
        out_empty = self.td / "ncu_empty_rm.json"
        run_diag("ncu", str(csv_p), "--raw-metrics", "nonexistent_counter_xyz", "--out", str(out_empty))
        self.assertEqual(json.loads(out_empty.read_text(encoding="utf-8"))["kernels"][0]["raw_metrics"], {})


class TestFaialAtomicAndMemcpyShimsContract(GpuDiagTestCase):
    """Contract: `gpu_diag.py faial` handles `<cuda/atomic>` and local scalar `__builtin_memcpy` without masking real data races."""

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live Faial shim verification")
    def test_faial_handles_cuda_atomic_ops_and_builtin_memcpy_and_catches_real_race(self) -> None:
        ok_cu = self.td / "atomic_clean.cu"
        ok_cu.write_text(
            "#include <cuda/atomic>\n"
            "#include <stdint.h>\n"
            "__global__ void k_atomic_ok(int* flag, float* out) {\n"
            "  int tid = threadIdx.x;\n"
            "  cuda::atomic_ref<int, cuda::thread_scope_device> ref(*flag);\n"
            "  int v = ref.load(cuda::memory_order_relaxed);\n"
            "  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);\n"
            "  int expected = 0;\n"
            "  (void)ref.compare_exchange_strong(expected, 1, cuda::memory_order_acq_rel);\n"
            "  float f = 0.0f;\n"
            "  __builtin_memcpy(&f, &v, sizeof(float));\n"
            "  out[tid] = f;\n"
            "}\n",
            encoding="utf-8",
        )
        res_ok = run_diag("faial", str(ok_cu), "--mode", "all", "-b", "128", check=False)
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stdout + res_ok.stderr)
        self.assertIn("DRF: PASS", res_ok.stdout)
        self.assertIn("COST[bc]: PASS", res_ok.stdout)

        # Negative / fail-closed contract: real SMEM race in a file including <cuda/atomic> MUST still fail DRF
        race_cu = self.td / "atomic_race.cu"
        race_cu.write_text(
            "#include <cuda/atomic>\n"
            "__global__ void k_atomic_race(int* out) {\n"
            "  __shared__ int sm[128];\n"
            "  sm[threadIdx.x] = threadIdx.x;\n"
            "  out[threadIdx.x] = sm[(threadIdx.x + 1) & 127];\n"
            "}\n",
            encoding="utf-8",
        )
        res_race = run_diag("faial", str(race_cu), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(res_race.returncode, 1, msg=res_race.stdout + res_race.stderr)
        self.assertIn("FAIAL_DRF_RACE", res_race.stdout)


class TestPatchedFaialEngineContract(GpuDiagTestCase):
    """Contract: SKILL.md §3.3 & docker/Dockerfile.faial — patched Faial OCaml engine models 8B/16B subwarp BC,
    bitwise/read-bounded loop ranges, native faial-cost --ignore-warp-ops, and --allow-ro-indirect-ptrs
    while remaining strictly fail-closed on true bank conflicts, SMEM races, and writable/atomic indirect pointers."""

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_uint4_and_uint2_subwarp_bc_exact_zero_broadcast_mixed_and_real_conflicts(self) -> None:
        # 1. Clean uint4 (16B) stride-12 + broadcast + mixed uint4/int in same kernel -> exact 0 BC
        ok_cu = self.td / "subwarp_bc_ok.cu"
        ok_cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_u4_stride12_and_bcast(const uint4* in, uint4* out) {\n"
            "  __shared__ uint4 sm[256];\n"
            "  int tid = threadIdx.x;\n"
            "  int row = tid >> 3;\n"
            "  int col = tid & 7;\n"
            "  sm[row * 12 + col] = in[tid];\n"
            "  __syncthreads();\n"
            "  uint4 a = sm[row * 12 + col];\n"
            "  uint4 b = sm[0];\n"
            "  out[tid] = make_uint4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);\n"
            "}\n"
            "__global__ void k_u2_linear(const uint2* in, uint2* out) {\n"
            "  __shared__ uint2 sm[128];\n"
            "  int tid = threadIdx.x;\n"
            "  sm[tid] = in[tid];\n"
            "  __syncthreads();\n"
            "  out[tid] = sm[tid];\n"
            "}\n"
            "__global__ void k_mixed_u4_i32(const uint4* in4, const int* ini, uint4* out4, int* outi) {\n"
            "  __shared__ uint4 sm4[128];\n"
            "  __shared__ int smi[128];\n"
            "  int tid = threadIdx.x;\n"
            "  sm4[tid] = in4[tid];\n"
            "  smi[tid] = ini[tid];\n"
            "  __syncthreads();\n"
            "  out4[tid] = sm4[tid];\n"
            "  outi[tid] = smi[tid];\n"
            "}\n",
            encoding="utf-8",
        )
        out_ok = self.td / "subwarp_ok.json"
        res_ok = run_diag("faial", str(ok_cu), "--mode", "all", "-b", "128", "--out", str(out_ok), check=False)
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stdout + res_ok.stderr)
        doc_ok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(doc_ok["drf"]["verdict"], "PASS")
        self.assertEqual(doc_ok["cost"]["bc"]["verdict"], "PASS")
        self.assertEqual(doc_ok["cost"]["bc"]["max_numeric_cost"], 0)
        by_name = {k["kernel"]: k for k in doc_ok["cost"]["bc"]["kernels"]}
        self.assertEqual(by_name["k_u4_stride12_and_bcast"].get("hardware_warp_size"), 8)
        self.assertEqual(by_name["k_u2_linear"].get("hardware_warp_size"), 16)

        # 2. Negative / fail-closed: true 8-way 16B conflict (stride 8 uint4 = 32 words)
        #    4 quarter-warps x 7 conflicts = 28 per access -> 2 accesses (store + load) = exact 56!
        bad_u4 = self.td / "uint4_conflict8.cu"
        bad_u4.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_u4_conflict8(const uint4* in, uint4* out) {\n"
            "  __shared__ uint4 sm[1024];\n"
            "  int tid = threadIdx.x;\n"
            "  sm[tid * 8] = in[tid];\n"
            "  __syncthreads();\n"
            "  out[tid] = sm[tid * 8];\n"
            "}\n",
            encoding="utf-8",
        )
        out_bad4 = self.td / "u4_bad.json"
        res_bad4 = run_diag("faial", str(bad_u4), "--mode", "bc", "-b", "128", "--out", str(out_bad4), check=False)
        self.assertEqual(res_bad4.returncode, 2, msg=res_bad4.stdout + res_bad4.stderr)
        doc_bad4 = json.loads(out_bad4.read_text(encoding="utf-8"))
        self.assertEqual(doc_bad4["cost"]["bc"]["max_numeric_cost"], 56)

        # 3. Negative / fail-closed: true 16-way 8B conflict (stride 16 uint2 = 32 words)
        #    2 half-warps x 15 conflicts = 30 per access -> 2 accesses (store + load) = exact 60!
        bad_u2 = self.td / "uint2_conflict16.cu"
        bad_u2.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_u2_conflict16(const uint2* in, uint2* out) {\n"
            "  __shared__ uint2 sm[2048];\n"
            "  int tid = threadIdx.x;\n"
            "  sm[tid * 16] = in[tid];\n"
            "  __syncthreads();\n"
            "  out[tid] = sm[tid * 16];\n"
            "}\n",
            encoding="utf-8",
        )
        out_bad2 = self.td / "u2_bad.json"
        res_bad2 = run_diag("faial", str(bad_u2), "--mode", "bc", "-b", "128", "--out", str(out_bad2), check=False)
        self.assertEqual(res_bad2.returncode, 2, msg=res_bad2.stdout + res_bad2.stderr)
        doc_bad2 = json.loads(out_bad2.read_text(encoding="utf-8"))
        self.assertEqual(doc_bad2["cost"]["bc"]["max_numeric_cost"], 60)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_bitwise_loop_range_lower_upper_and_uniform_read_bound_passes_all_modes(self) -> None:
        cu = self.td / "bitwise_range_ok.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_bitwise_range(const int* pos_ptr, const float* x, float* out, int max_seq) {\n"
            "  int tid = threadIdx.x;\n"
            "  int lim = (max_seq < (1 + pos_ptr[0])) ? max_seq : (1 + pos_ptr[0]);\n"
            "  float acc = 0.0f;\n"
            "  for (int t = (tid >> 5); t < lim; t += 32) {\n"
            "    acc += x[t];\n"
            "  }\n"
            "  for (int k = ((tid & 7) ^ 3); k < 16; k += 8) {\n"
            "    acc += x[k];\n"
            "  }\n"
            "  for (int u = 0; u < (8 + (tid & 3)); ++u) {\n"
            "    acc += x[u];\n"
            "  }\n"
            "  out[tid] = acc;\n"
            "}\n",
            encoding="utf-8",
        )
        res = run_diag("faial", str(cu), "--mode", "all", "-b", "128", "-p", "max_seq=128", check=False)
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("DRF: PASS", res.stdout)
        self.assertIn("COST[bc]: PASS", res.stdout)
        self.assertIn("COST[ua]: PASS", res.stdout)
        self.assertNotIn("Unsupported loop range", res.stdout)
        self.assertNotIn("Not_implemented", res.stdout)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_ro_indirect_ptr_byval_args_passes_drf_catches_smem_race_and_rejects_writes_and_atomics(self) -> None:
        # 1. Clean read-only by-value descriptor struct (exact MoE pattern rejected without --allow-ro-indirect-ptrs)
        ro_ok = self.td / "moe_byval_ro_ok.cu"
        ro_ok.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "struct ExpertDesc { const int* W_ptr; };\n"
            "struct MoeArgs { const ExpertDesc* experts; };\n"
            "__global__ void k_moe_ro_ok(MoeArgs args, int* out) {\n"
            "  __shared__ int sm[128];\n"
            "  int tid = threadIdx.x;\n"
            "  ExpertDesc d = args.experts[blockIdx.x];\n"
            "  sm[tid] = d.W_ptr[tid];\n"
            "  __syncthreads();\n"
            "  out[tid] = sm[tid];\n"
            "}\n",
            encoding="utf-8",
        )
        res_ok = run_diag("faial", str(ro_ok), "--mode", "all", "-b", "128", check=False)
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stdout + res_ok.stderr)
        self.assertIn("DRF: PASS", res_ok.stdout)
        self.assertIn("COST[bc]: PASS", res_ok.stdout)

        # 2. Same by-value read-only descriptor WITH real SMEM race -> MUST still report FAIAL_DRF_RACE
        ro_race = self.td / "moe_byval_ro_race.cu"
        ro_race.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "struct ExpertDesc { const int* W_ptr; };\n"
            "struct MoeArgs { const ExpertDesc* experts; };\n"
            "__global__ void k_moe_ro_race(MoeArgs args, int* out) {\n"
            "  __shared__ int sm[128];\n"
            "  int tid = threadIdx.x;\n"
            "  ExpertDesc d = args.experts[blockIdx.x];\n"
            "  sm[tid] = d.W_ptr[tid];\n"
            "  out[tid] = sm[(tid + 1) & 127];\n"
            "}\n",
            encoding="utf-8",
        )
        res_race = run_diag("faial", str(ro_race), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(res_race.returncode, 1, msg=res_race.stdout + res_race.stderr)
        self.assertIn("FAIAL_DRF_RACE", res_race.stdout)

        # 3. WRITABLE by-value indirect pointer -> MUST still be rejected fail-closed (`pointer-from-memory`)
        rw_bad = self.td / "moe_byval_rw_reject.cu"
        rw_bad.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "struct ExpertDescW { int* out_ptr; };\n"
            "struct MoeArgsW { const ExpertDescW* experts; };\n"
            "__global__ void k_moe_rw_bad(MoeArgsW args) {\n"
            "  int tid = threadIdx.x;\n"
            "  ExpertDescW d = args.experts[blockIdx.x];\n"
            "  d.out_ptr[tid] = tid;\n"
            "}\n",
            encoding="utf-8",
        )
        res_rw = run_diag("faial", str(rw_bad), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(res_rw.returncode, 1, msg=res_rw.stdout + res_rw.stderr)
        self.assertIn("FAIAL_DRF_REJECTED", res_rw.stdout)
        self.assertIn("pointer-from-memory", res_rw.stdout)

        # 4. ATOMIC through by-value indirect pointer -> MUST also be rejected fail-closed (`pointer-from-memory`)
        atom_bad = self.td / "moe_byval_atomic_reject.cu"
        atom_bad.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "struct ExpertDescW { int* out_ptr; };\n"
            "struct MoeArgsW { const ExpertDescW* experts; };\n"
            "__global__ void k_moe_atomic_bad(MoeArgsW args) {\n"
            "  int tid = threadIdx.x;\n"
            "  ExpertDescW d = args.experts[blockIdx.x];\n"
            "  atomicAdd(&d.out_ptr[tid], 1);\n"
            "}\n",
            encoding="utf-8",
        )
        res_atom = run_diag("faial", str(atom_bad), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(res_atom.returncode, 1, msg=res_atom.stdout + res_atom.stderr)
        self.assertIn("FAIAL_DRF_REJECTED", res_atom.stdout)
        self.assertIn("pointer-from-memory", res_atom.stdout)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_faial_cost_native_ignore_warp_ops_without_macro_shims(self) -> None:
        cu = self.td / "native_warp_cost.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_warp_native(const int* in, int* out) {\n"
            "  __shared__ int sm[128];\n"
            "  int tid = threadIdx.x;\n"
            "  sm[tid] = in[tid];\n"
            "  __syncthreads();\n"
            "  int v = __shfl_xor_sync(0xFFFFFFFFu, sm[tid], 16);\n"
            "  out[tid] = __reduce_max_sync(0xFFFFFFFFu, v);\n"
            "}\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                "docker", "run", "--rm", "-v", f"{self.td}:/w:ro",
                "--entrypoint", "/usr/local/bin/faial-cost",
                "gpu-triage-faial:2024.08",
                "--metric", "bc", "--bc-delin", "-b", "128",
                "--ignore-warp-ops", "--opaque-calls=skip-without-arrays",
                "--json", "/w/native_warp_cost.cu",
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertEqual(len(doc["kernels"]), 1)
        self.assertEqual(doc["kernels"][0]["kernel_name"], "k_warp_native")
        self.assertEqual(doc["kernels"][0]["total_cost"], "0")

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_switch_fallthrough_return_templated_math_and_uniform_loop_bounds(self) -> None:
        # Covers:
        # 1) switch statements with return-terminated cases and sequential fall-through
        # 2) fmaxf / fmaf inside templated __device__ helpers
        # 3) tid / tid>>5 lower bounds with uniform ternary/product upper bounds and reversed subtraction guards
        ok_cu = self.td / "switch_math_loop_ok.cu"
        ok_cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <math.h>\n"
            "#include <stdint.h>\n"
            "template <int SCALE>\n"
            "__device__ __forceinline__ float dev_act(int op, float x, float y) {\n"
            "  switch (op) {\n"
            "    case 0: return fmaf(x, (float)SCALE, y);\n"
            "    case 1: return fmaxf(x, y);\n"
            "    default: return x;\n"
            "  }\n"
            "}\n"
            "__global__ void k_hist_clean(const float* in, float* out1, float* out2, int op, int m_tokens, int hidden_dim, int fwht_block) {\n"
            "  __shared__ float sm[128];\n"
            "  int tid = threadIdx.x;\n"
            "  float acc = 0.0f;\n"
            "  switch (op) {\n"
            "    case 2: acc += in[tid];\n"
            "    case 1: acc = dev_act<127>(op, acc, in[tid]); break;\n"
            "    default: acc = in[tid]; break;\n"
            "  }\n"
            "  sm[tid] = acc;\n"
            "  __syncthreads();\n"
            "  for (int i = tid; i < (m_tokens * hidden_dim); i += 128) {\n"
            "    out1[i] = sm[tid];\n"
            "  }\n"
            "  int grp_cnt = hidden_dim / ((fwht_block == 64) ? 64 : 128);\n"
            "  if ((tid & 31) == 0) {\n"
            "    for (int g = (tid >> 5); g < grp_cnt; g += 4) {\n"
            "      out2[g] = sm[tid];\n"
            "    }\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )
        res_ok = run_diag(
            "faial", str(ok_cu), "--mode", "all", "-b", "128",
            "-p", "m_tokens=4", "-p", "hidden_dim=256", "-p", "fwht_block=64",
            check=False,
        )
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stdout + res_ok.stderr)
        self.assertIn("DRF: PASS", res_ok.stdout)
        self.assertIn("COST[bc]: PASS", res_ok.stdout)
        self.assertIn("COST[ua]: PASS", res_ok.stdout)
        self.assertNotIn("D_lang.lower_switch", res_ok.stdout + res_ok.stderr)
        self.assertNotIn("Unsupported loop range", res_ok.stdout + res_ok.stderr)

        # Negative / fail-closed: a data race inside a fall-through case body MUST still be caught!
        race_sw = self.td / "hist_switch_ft_race.cu"
        race_sw.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_sw_ft_race(int* out, int op) {\n"
            "  __shared__ int sm[128];\n"
            "  int tid = threadIdx.x;\n"
            "  switch (op) {\n"
            "    case 2: sm[tid] = tid;\n"
            "    case 1: out[tid] = sm[(tid + 1) & 127]; break;\n"
            "    default: break;\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )
        res_sw_race = run_diag("faial", str(race_sw), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(res_sw_race.returncode, 1, msg=res_sw_race.stdout + res_sw_race.stderr)
        self.assertIn("FAIAL_DRF_RACE", res_sw_race.stdout)

        # Issue #64: reversed subtraction loop guard `for (m = 0; p_Np - m; m += 2)` (DRF + racy soundness)
        sub_ok = self.td / "for_sub_cond_drf.cu"
        sub_ok.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_sub_ok(float* a, int p_Np) {\n"
            "  for (int m = 0; p_Np - m; m += 2) {\n"
            "    if (threadIdx.x < 2) a[m + threadIdx.x] = 1.0f;\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )
        res_sub_ok = run_diag("faial", str(sub_ok), "--mode", "drf", "-b", "32", check=False)
        self.assertEqual(res_sub_ok.returncode, 0, msg=res_sub_ok.stdout + res_sub_ok.stderr)
        self.assertIn("DRF: PASS", res_sub_ok.stdout)

        sub_race = self.td / "for_sub_cond_racy.cu"
        sub_race.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_sub_race(float* a, int p_Np) {\n"
            "  for (int m = 0; p_Np - m; m += 2) {\n"
            "    if (threadIdx.x < 4) a[m + threadIdx.x] = 1.0f;\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )
        res_sub_race = run_diag("faial", str(sub_race), "--mode", "drf", "-b", "32", check=False)
        self.assertEqual(res_sub_race.returncode, 1, msg=res_sub_race.stdout + res_sub_race.stderr)
        self.assertIn("FAIAL_DRF_RACE", res_sub_race.stdout)


class TestAgyTriageGuardPublicContract(GpuDiagTestCase):
    """Contract: `agy_triage_guard.py` stdin/stdout protojson lifecycle (PostToolUse + Stop)."""

    def test_stop_prunes_deleted_file_faial_warnings_via_public_hook_protocol(self) -> None:
        art_dir = self.td / "art_deleted"
        art_dir.mkdir()
        transcript = self.td / "transcript_deleted.jsonl"
        stale_cu = self.td / "stale_kernel.cu"
        stale_cu.write_text("__global__ void k(){}\n", encoding="utf-8")

        # 1. PostToolUse records a real Faial UA warning on `stale_cu`
        _write_transcript_cmd_output(
            transcript, 10,
            f"Faial (ua): {stale_cu} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_COST_UA_WARNING: undefined variable: head_dim\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "stepIdx": 10,
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": f"python3 {DIAG} faial {stale_cu} --mode ua"},
            },
            "error": "exit status 1",
        })

        # While file exists, Stop MUST block with decision=continue
        stop_live = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
            "continuationActive": False,
        })
        self.assertEqual(stop_live.get("decision"), "continue")
        self.assertIn("FAIAL_COST_UA_WARNING", stop_live.get("reason", ""))

        # Once `stale_cu` is deleted from disk, Stop MUST prune stale warning and allow stopping
        stale_cu.unlink()
        stop_after_del = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
            "continuationActive": False,
        })
        self.assertEqual(stop_after_del, {})

    def test_sanitize_pass_exempts_faial_timeout_but_never_real_drf_race_via_public_hook(self) -> None:
        art_dir = self.td / "art_exempt"
        art_dir.mkdir()
        transcript = self.td / "transcript_exempt.jsonl"
        cu_to = self.td / "timeout_kernel.cu"
        cu_to.write_text("__global__ void k(){}\n", encoding="utf-8")
        cu_race = self.td / "race_kernel.cu"
        cu_race.write_text("__global__ void k(){}\n", encoding="utf-8")

        # 1. Faial timeout on cu_to blocks Stop before sanitize
        _write_transcript_cmd_output(
            transcript, 20,
            f"Faial (drf): {cu_to} | FAIL (1 failure(s))\n  [FAIL] FAIAL_DRF_TIMEOUT(45s)\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "stepIdx": 20,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu_to} --mode drf"}},
            "error": "exit status 1",
        })
        self.assertEqual(
            _invoke_guard({
                "hookEventName": "Stop",
                "artifactDirectoryPath": str(art_dir),
                "terminationReason": "NO_TOOL_CALL",
                "fullyIdle": True,
            }).get("decision"),
            "continue",
        )

        # 2. Passing 4-tool sanitize exempts FAIAL_DRF_TIMEOUT
        _write_transcript_cmd_output(transcript, 21, "Compute-Sanitizer (4-tool): PASS\n")
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "stepIdx": 21,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} sanitize -- ./test_bin"}},
            "error": "",
        })
        self.assertEqual(
            _invoke_guard({
                "hookEventName": "Stop",
                "artifactDirectoryPath": str(art_dir),
                "terminationReason": "NO_TOOL_CALL",
                "fullyIdle": True,
            }),
            {},
        )

        # 3. Real FAIAL_DRF_RACE MUST NEVER be exempted even after sanitize_ok=True
        #    (even if the same warning line also mentions an exempt analyzer note like `Unsupported loop range`)
        _write_transcript_cmd_output(
            transcript, 22,
            f"Faial (drf): {cu_race} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_bad (Unsupported loop range)\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "stepIdx": 22,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu_race} --mode drf"}},
            "error": "exit status 1",
        })
        stop_race = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
        })
        self.assertEqual(stop_race.get("decision"), "continue")
        self.assertIn("FAIAL_DRF_RACE", stop_race.get("reason", ""))

    def test_readonly_external_faial_outside_workspace_does_not_block_stop_while_in_workspace_or_edited_blocks(self) -> None:
        art_dir = self.td / "art_scope"
        art_dir.mkdir()
        transcript = self.td / "transcript_scope.jsonl"
        ws = self.td / "ws_active"
        ext = self.td / "other_repo"
        (ws / ".git").mkdir(parents=True)
        (ext / ".git").mkdir(parents=True)
        ws_cu = ws / "in_ws.cu"
        ws_cu.write_text("__global__ void k_ws(){}\n", encoding="utf-8")
        ext_cu = ext / "untouched_ext.cuh"
        ext_cu.write_text("__global__ void k_ext(){}\n", encoding="utf-8")
        ed_ext_cu = ext / "edited_ext.cu"
        ed_ext_cu.write_text("__global__ void k_ed_ext(){}\n", encoding="utf-8")

        # 1. Read-only faial on untouched external file outside workspacePaths MUST NOT block Stop
        _write_transcript_cmd_output(
            transcript, 30,
            f"Faial (drf): {ext_cu} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_ext [CIDI] untouched_ext.cuh:1\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "workspacePaths": [str(ws)],
            "stepIdx": 30,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {ext_cu} --mode drf"}},
            "error": "exit status 1",
        })
        self.assertEqual(
            _invoke_guard({
                "hookEventName": "Stop",
                "artifactDirectoryPath": str(art_dir),
                "workspacePaths": [str(ws)],
                "terminationReason": "NO_TOOL_CALL",
                "fullyIdle": True,
            }),
            {},
        )

        # 2. Fail-closed: warning on IN-WORKSPACE file MUST block Stop
        _write_transcript_cmd_output(
            transcript, 31,
            f"Faial (drf): {ws_cu} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_ws [CIDI] in_ws.cu:1\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "workspacePaths": [str(ws)],
            "stepIdx": 31,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {ws_cu} --mode drf"}},
            "error": "exit status 1",
        })
        st_ws = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "workspacePaths": [str(ws)],
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
        })
        self.assertEqual(st_ws.get("decision"), "continue")
        self.assertIn("k_ws", st_ws.get("reason", ""))
        self.assertNotIn("k_ext", st_ws.get("reason", ""))

        # 3. Clear ws_cu, then verify EDITED external file STILL blocks Stop
        _write_transcript_cmd_output(transcript, 32, f"Faial (drf): {ws_cu} | PASS\n")
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "workspacePaths": [str(ws)],
            "stepIdx": 32,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {ws_cu} --mode drf"}},
            "error": "",
        })
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "workspacePaths": [str(ws)],
            "stepIdx": 33,
            "toolCall": {"name": "edit_file", "args": {"Path": str(ed_ext_cu)}},
            "error": "",
        })
        _write_transcript_cmd_output(
            transcript, 34,
            f"Faial (drf): {ed_ext_cu} | FAIL (1 failure(s))\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_ed_ext [CIDI] edited_ext.cu:1\n",
        )
        _invoke_guard({
            "hookEventName": "PostToolUse",
            "artifactDirectoryPath": str(art_dir),
            "transcriptPath": str(transcript),
            "workspacePaths": [str(ws)],
            "stepIdx": 34,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {ed_ext_cu} --mode drf"}},
            "error": "exit status 1",
        })
        st_ed = _invoke_guard({
            "hookEventName": "Stop",
            "artifactDirectoryPath": str(art_dir),
            "workspacePaths": [str(ws)],
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
        })
        self.assertEqual(st_ed.get("decision"), "continue")
        self.assertIn("k_ed_ext", st_ed.get("reason", ""))

    def test_guard_per_file_sanitize_clearing_and_multi_file_dirty_tracking(self) -> None:
        art_dir = self.td / "art_multi"
        art_dir.mkdir()
        tr = self.td / "tr_multi.jsonl"
        cu_a = self.td / "a_race.cu"
        cu_b = self.td / "b_timeout.cu"
        cu_a.write_text("__shared__ int s[32]; __syncthreads();\n", encoding="utf-8")
        cu_b.write_text("__shared__ int s[32]; __syncthreads();\n", encoding="utf-8")

        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "stepIdx": 1, "toolCall": {"name": "edit_file", "args": {"Path": str(cu_a)}}, "error": ""})
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "stepIdx": 2, "toolCall": {"name": "edit_file", "args": {"Path": str(cu_b)}}, "error": ""})

        _write_transcript_cmd_output(tr, 3, f"Faial (drf): {cu_a} | FAIL (1 failure(s))\n  [FAIL] FAIAL_DRF_RACE(rc=0): k_a\n")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "transcriptPath": str(tr), "stepIdx": 3, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu_a} --mode drf"}}, "error": "exit status 1"})
        _write_transcript_cmd_output(tr, 4, f"Faial (drf): {cu_b} | FAIL (1 failure(s))\n  [FAIL] FAIAL_DRF_TIMEOUT(45s)\n")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "transcriptPath": str(tr), "stepIdx": 4, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu_b} --mode drf"}}, "error": "exit status 1"})

        _write_transcript_cmd_output(tr, 5, "Compute-Sanitizer (4-tool): PASS\n")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art_dir), "transcriptPath": str(tr), "stepIdx": 5, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} sanitize -- ./bin"}}, "error": ""})
        st = _invoke_guard({"hookEventName": "Stop", "artifactDirectoryPath": str(art_dir), "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(st.get("decision"), "continue")
        self.assertIn("a_race.cu", st.get("reason", ""))
        self.assertNotIn("b_timeout.cu", st.get("reason", ""), msg=f"b_timeout.cu stayed stuck in unverified_faial_cuda after sanitize: {st}")

        art2 = self.td / "art_dirty"
        art2.mkdir()
        cu_c = self.td / "c_keep.cu"
        cu_d = self.td / "d_del.cu"
        cu_c.write_text("__global__ void kc(){}\n", encoding="utf-8")
        cu_d.write_text("__global__ void kd(){}\n", encoding="utf-8")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art2), "stepIdx": 10, "toolCall": {"name": "edit_file", "args": {"Path": str(cu_c)}}, "error": ""})
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art2), "stepIdx": 11, "toolCall": {"name": "edit_file", "args": {"Path": str(cu_d)}}, "error": ""})
        cu_d.unlink()
        st2 = _invoke_guard({"hookEventName": "Stop", "artifactDirectoryPath": str(art2), "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(st2.get("decision"), "continue", msg=f"Deleting d_del.cu wrongly cleared dirty_after_edit for c_keep.cu: {st2}")
        self.assertIn("c_keep.cu", st2.get("reason", ""))

    def test_guard_verify_python_m_unittest_and_check_coverage_manifest_match(self) -> None:
        art = self.td / "art_cov_match"
        art.mkdir()
        tr = self.td / "tr_cov_match.jsonl"
        cu = self.td / "k_mod.cu"
        cu.write_text("__global__ void km() {}\n", encoding="utf-8")

        # 1) `echo "nvcc"` MUST NOT clear dirty_after_edit; `python3 -m unittest` MUST clear it
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "stepIdx": 1, "toolCall": {"name": "edit_file", "args": {"Path": str(cu)}}, "error": ""})
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 2, "toolCall": {"name": "run_command", "args": {"CommandLine": 'echo "nvcc ok"'}}, "error": ""})
        st_echo = _invoke_guard({"hookEventName": "Stop", "artifactDirectoryPath": str(art), "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(st_echo.get("decision"), "continue")

        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 3, "toolCall": {"name": "run_command", "args": {"CommandLine": "python3 -m unittest discover -s tests"}}, "error": ""})
        st_ut = _invoke_guard({"hookEventName": "Stop", "artifactDirectoryPath": str(art), "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(st_ut, {})

        # 2) `check-coverage` on a DIFFERENT manifest file MUST NOT clear pending_manifest
        mf_a = self.td / "mf_a.json"
        mf_b = self.td / "mf_b.json"
        mf_a.write_text(json.dumps({"kind": "manifest", "manifest_sha256": "aaa", "findings": [{"id": "F001"}]}), encoding="utf-8")
        mf_b.write_text(json.dumps({"kind": "manifest", "manifest_sha256": "bbb", "findings": [{"id": "F001"}]}), encoding="utf-8")
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 4, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} manifest --out {mf_a}"}}, "error": ""})
        _write_transcript_cmd_output(tr, 5, '{"kind": "coverage", "passed": true}\n')
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 5, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_b} {self.td}/resp_b.json"}}, "error": ""})
        pre_denied = _invoke_guard({"hookEventName": "PreToolUse", "artifactDirectoryPath": str(art), "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "__global__ void km() {}"}}})
        self.assertEqual(pre_denied.get("decision"), "deny", msg=f"Mismatched check-coverage wrongly cleared pending_manifest: {pre_denied}")

        # Passing check-coverage on the ACTUAL pending manifest mf_a MUST clear it
        _write_transcript_cmd_output(tr, 6, '{"kind": "coverage", "passed": true}\n')
        _invoke_guard({"hookEventName": "PostToolUse", "artifactDirectoryPath": str(art), "transcriptPath": str(tr), "stepIdx": 6, "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf_a} {self.td}/resp_a.json"}}, "error": ""})
        pre_ok = _invoke_guard({"hookEventName": "PreToolUse", "artifactDirectoryPath": str(art), "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "__global__ void km() {}"}}})
        self.assertEqual(pre_ok.get("decision"), "allow")



if __name__ == "__main__":
    unittest.main()
