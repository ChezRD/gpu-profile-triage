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
    """Contract: `gpu_diag.py faial` shims `<cuda/atomic>` and `__builtin_memcpy` without masking real data races."""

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


if __name__ == "__main__":
    unittest.main()
