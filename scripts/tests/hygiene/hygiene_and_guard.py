"""Hygiene clones, dead helpers, slowpath classification, and guard hooks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest

from ..fixtures import load_fixture, write_fixture
from ..helpers import (
    DIAG,
    _has_ptxas_backend,
    _jscpd_available,
    run_diag,
)


class HygieneAndGuardMixin:
    def test_66_hygiene_duplicate_includes_kernel_zoo_and_hardcoded_launch_magic(self) -> None:
        # Contract (Requirement 4):
        # `hygiene --strict` MUST catch:
        #   1) `DUPLICATE_INCLUDE` within a TU (while allowing mutually exclusive `#ifdef/#else` includes)
        #   2) `DUPLICATE_KERNEL_FAMILY` for parallel/overlapping `__global__` kernels of the same op
        #      (e.g. `k_mtp_attn_decode_k5v5` + `k_attn_decode_k5v5_dp4a_m1` or duplicate `splitkv_reduce`)
        #   3) `HARDCODED_LAUNCH_MAGIC` for hardcoded split/batch/tile constants (`DF_ATTN_SPLIT 8`, `768 / 96` in `<<<...>>>`)
        #      while allowing dynamic makespan/profile launches and normal `(n + 255) / 256, 256`.
        bad_dir = self.td / "hyg_bad"
        bad_dir.mkdir()
        (bad_dir / "main_bad.cu").write_text(
            load_fixture("hygiene/hygiene_and_guard/test_66_hygiene_duplicate_includes_kernel_zoo_an.cu"),
            encoding="utf-8",
        )
        out_bad = self.td / "hyg_bad.json"
        r_bad = run_diag("hygiene", str(bad_dir), "--strict", "--no-dup-check", "--out", str(out_bad), check=False)
        self.assertEqual(r_bad.returncode, 1, f"Expected hygiene --strict FAIL on bad TU:\n{r_bad.stdout}")
        db = json.loads(out_bad.read_text(encoding="utf-8"))
        rules_hit = {v["rule"] for v in db["violations"]}
        self.assertIn("DUPLICATE_INCLUDE", rules_hit, db["violations"])
        self.assertIn("DUPLICATE_KERNEL_FAMILY", rules_hit, db["violations"])
        self.assertIn("HARDCODED_LAUNCH_MAGIC", rules_hit, db["violations"])
        self.assertGreaterEqual(db["summary"]["duplicate_includes"], 1)
        self.assertGreaterEqual(db["summary"]["duplicate_kernel_families"], 2)
        self.assertGreaterEqual(db["summary"]["hardcoded_launch_magic"], 2)

        # Clean TU: mutually exclusive `#ifdef/#else` include, distinct kernel stages, makespan/dynamic launch -> PASS!
        ok_dir = self.td / "hyg_ok"
        ok_dir.mkdir()
        (ok_dir / "main_ok.cu").write_text(
            load_fixture("hygiene/hygiene_and_guard/test_66_hygiene_duplicate_includes_kernel_zoo_an_02.cu"),
            encoding="utf-8",
        )
        out_ok = self.td / "hyg_ok.json"
        r_ok = run_diag("hygiene", str(ok_dir), "--strict", "--no-dup-check", "--out", str(out_ok), check=False)
        self.assertEqual(r_ok.returncode, 0, f"Clean TU must pass hygiene --strict:\n{r_ok.stdout}")
        dok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(dok["summary"]["duplicate_includes"], 0)
        self.assertEqual(dok["summary"]["duplicate_kernel_families"], 0)
        self.assertEqual(dok["summary"]["hardcoded_launch_magic"], 0)

    @unittest.skipUnless(_jscpd_available(), "Requires jscpd")
    def test_67b_hygiene_min6_jscpd_clones_live(self) -> None:
        """Default hygiene jscpd min-lines=6, min-tokens=50 across .cuh & .hpp fails closed on clones."""
        dup_dir = self.td / "hyg_min6"
        dup_dir.mkdir()
        write_fixture(dup_dir, "hygiene/hygiene_and_guard/test_67b_part_a.cuh", "part_a.cuh")
        write_fixture(dup_dir, "hygiene/hygiene_and_guard/test_67b_part_b.hpp", "part_b.hpp")
        write_fixture(dup_dir, "hygiene/hygiene_and_guard/test_67b_entry_dup.cu", "entry_dup.cu")
        out_dup = self.td / "hyg_min6.json"
        r_dup = run_diag("hygiene", str(dup_dir), "--strict", "--out", str(out_dup), check=False)
        self.assertEqual(r_dup.returncode, 1, f"Expected default min-lines=6 jscpd FAIL:\n{r_dup.stdout}")
        d_dup = json.loads(out_dup.read_text(encoding="utf-8"))
        self.assertEqual(d_dup["duplicates"]["min_lines"], 6)
        self.assertEqual(d_dup["duplicates"]["min_tokens"], 50)
        self.assertGreaterEqual(d_dup["summary"]["duplicate_clones"], 1)
        self.assertEqual(d_dup["summary"]["dead_helper_count"], 0)
        self.assertTrue(any(v["rule"] == "CODE_DUPLICATION" for v in d_dup["violations"]), d_dup["violations"])

    def test_67_hygiene_min6_jscpd_and_dead_device_inline_helpers(self) -> None:
        # C++/CUDA deadwood (`dead_helper_count == 0`, transitive + self-recursion + fwd-decl)
        dead_dir = self.td / "hyg_dead"
        dead_dir.mkdir()
        (dead_dir / "helpers.cuh").write_text(
            load_fixture("hygiene/hygiene_and_guard/test_67_hygiene_min6_jscpd_and_dead_device_inlin.cu"),
            encoding="utf-8",
        )
        (dead_dir / "entry.cu").write_text(
            load_fixture("hygiene/hygiene_and_guard/test_67_hygiene_min6_jscpd_and_dead_device_inlin_02.cu"),
            encoding="utf-8",
        )
        out_dead = self.td / "hyg_dead.json"
        r_dead = run_diag("hygiene", str(dead_dir), "--strict", "--no-dup-check", "--out", str(out_dead), check=False)
        self.assertEqual(r_dead.returncode, 1, f"Expected DEAD_DEVICE_HELPER FAIL:\n{r_dead.stdout}")
        d_dead = json.loads(out_dead.read_text(encoding="utf-8"))
        self.assertFalse(d_dead["passed"])
        self.assertEqual(d_dead["summary"]["dead_helper_count"], 4, d_dead.get("dead_helpers"))
        dead_names = {h["name"] for h in (d_dead.get("dead_helpers") or [])}
        self.assertEqual(dead_names, {"dead_direct", "dead_chain_a", "dead_chain_b", "dead_self_rec"})
        for live_name in ("live_helper", "live_chain_leaf", "live_tpl", "live_cb", "trait_op"):
            self.assertNotIn(live_name, dead_names)
        dead_viols = [v for v in d_dead["violations"] if v["rule"] == "DEAD_DEVICE_HELPER"]
        self.assertEqual(len(dead_viols), 4)
        self.assertTrue(all(v["severity"] == "HIGH" for v in dead_viols))

        # `--no-dead-helpers` opt-out bypasses dead helper check cleanly
        r_nodh = run_diag("hygiene", str(dead_dir), "--strict", "--no-dup-check", "--no-dead-helpers", check=False)
        self.assertEqual(r_nodh.returncode, 0, f"--no-dead-helpers should pass:\n{r_nodh.stdout}")

        # Clean TU with 0 dead helpers passes with dead_helper_count == 0
        clean_dir = self.td / "hyg_clean_dh"
        clean_dir.mkdir()
        (clean_dir / "clean.cu").write_text(
            "__device__ __forceinline__ int used_fn(int x) { return x + 42; }\n"
            "__global__ void k_clean(int* out) { out[threadIdx.x] = used_fn(threadIdx.x); }\n",
            encoding="utf-8",
        )
        out_clean = self.td / "hyg_clean_dh.json"
        r_clean = run_diag("hygiene", str(clean_dir), "--strict", "--no-dup-check", "--out", str(out_clean), check=False)
        self.assertEqual(r_clean.returncode, 0, f"Clean TU must pass:\n{r_clean.stdout}")
        d_clean = json.loads(out_clean.read_text(encoding="utf-8"))
        self.assertEqual(d_clean["summary"]["dead_helper_count"], 0)

        # Isolated `.cuh` header: auto mode skips cross-TU dead check, `--check-dead-helpers` forces it fail-closed
        iso_h = self.td / "isolated_lib.cuh"
        iso_h.write_text(
            "// DEAD_HELPER_OK(reason=short)\n"
            "__device__ __forceinline__ int unused_iso(int x) { return x * 5; }\n",
            encoding="utf-8",
        )
        r_iso_auto = run_diag("hygiene", str(iso_h), "--strict", "--no-dup-check", check=False)
        self.assertEqual(r_iso_auto.returncode, 0, f"Isolated .cuh auto mode should not false-positive:\n{r_iso_auto.stdout}")
        r_iso_force = run_diag("hygiene", str(iso_h), "--strict", "--no-dup-check", "--check-dead-helpers", check=False)
        self.assertEqual(r_iso_force.returncode, 1, f"--check-dead-helpers must catch unused helper & reject short reason:\n{r_iso_force.stdout}")
        self.assertIn("DEAD_DEVICE_HELPER", r_iso_force.stdout)

    # 74. ptxas 13+ WARPSYNC+SHFL spilling trampoline detection (fail-closed) + KB card routing
    def test_74_ptxas_warpsync_shfl_trampoline_spill_kb_and_gate(self) -> None:
        from gpu_diag_lib.ptxas_tool import inspect_cubin_sass_metrics

        # (1) Real nvcc 13.5 sm_89 SASS: spilling WARPSYNC+SHFL RET.REL.NODEC trampoline MUST NOT be filtered!
        spilling_sass = load_fixture("hygiene/hygiene_and_guard/test_74_ptxas_warpsync_shfl_trampoline_spill_kb_.sass")
        m = inspect_cubin_sass_metrics(spilling_sass)
        sp = m["_Z18k_div_shfl_spilledPv"]
        self.assertEqual(sp["calls"], 2, sp)
        self.assertEqual(sp["exit_trampolines"], 0, sp)
        self.assertEqual(sp["shfl_trampoline_spills"], 2, sp)
        self.assertEqual(sp["stl"], 2, sp)
        self.assertEqual(sp["ldl"], 3, sp)
        self.assertTrue(any("SHFL_TRAMPOLINE_SPILL" in d for d in sp["call_details"]), sp["call_details"])

        # Control: clean 4-inst non-spilling WARPSYNC+SHFL micro-thunk remains filtered
        cl = m["_Z16k_clean_shfl_thkPv"]
        self.assertEqual(cl["calls"], 0, cl)
        self.assertEqual(cl["exit_trampolines"], 1, cl)
        self.assertEqual(cl["shfl_trampoline_spills"], 0, cl)

        # (2) KB card read, BM25 search, and advise routing
        want_id = "ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap"
        r_read = run_diag("recipes", "--read", want_id)
        self.assertIn("RET.REL.NODEC", r_read.stdout)
        self.assertIn("LDL.LU", r_read.stdout)

        r_q = run_diag("recipes", "--search", "CALL.REL.NOINC RET.REL.NODEC WARPSYNC SHFL STL LDL.LU trampoline spill", "--top", "3", "--json")
        hits = [item["id"] for item in json.loads(r_q.stdout)["recipes"]]
        self.assertIn(want_id, hits, f"BM25 missed {want_id}: {hits}")

        manifest = {
            "kind": "manifest",
            "verdict": "CONTINUE",
            "findings": [
                {
                    "id": "F001",
                    "tier": 4,
                    "severity": "HIGH",
                    "category": "AUDIT_SPILL",
                    "loss_ms": 2.2,
                    "title": "[PTXAS] k_unrolled: SHFL_TRAMPOLINE_SPILL CALL.REL.NOINC -> RET.REL.NODEC STL LDL.LU",
                    "detail": "WARPSYNC + SHFL.IDX outlined trampoline spilling R0 via STL [R1+0x4] / LDL.LU",
                }
            ],
        }
        mf = self.td / "shfl_tramp_manifest.json"
        mf.write_text(json.dumps(manifest), encoding="utf-8")
        out_adv = self.td / "shfl_tramp_adv.json"
        run_diag("advise", str(mf), "--backend", "cuda", "--out", str(out_adv))
        adv = json.loads(out_adv.read_text(encoding="utf-8"))
        # ANTI card must surface #1 in anti_warnings for spilling SHFL trampoline findings
        rec = adv["recommendations"][0]
        anti_ids = [r["id"] for r in rec.get("anti_warnings", [])]
        self.assertEqual(anti_ids[0], want_id, rec)

    # 78. ptxas-matrix ELF callee classification: user __noinline__ vs compiler math slowpath & --allow-noinline anti-bypass
    @unittest.skipUnless(_has_ptxas_backend("sm_89"), "Requires host nvcc+cuobjdump or Docker")
    def test_78b_ptxas_matrix_noinline_and_slowpath_live(self) -> None:
        cu_ni = self.td / "ptxas_ni_78.cu"
        cu_ni.write_text(
            load_fixture("hygiene/hygiene_and_guard/test_78b_ptxas_matrix_noinline_and_slowpath_live.cu"),
            encoding="utf-8",
        )
        # (1) Default (no --allow-noinline): STILL fails closed, but names the ELF callee `phase_a_helper[noinline]` + hint
        r_def = run_diag("ptxas-matrix", str(cu_ni), "--archs", "sm_89", check=False)
        self.assertEqual(r_def.returncode, 1, r_def.stdout + r_def.stderr)
        self.assertIn("phase_a_helper[noinline]", r_def.stdout)
        self.assertIn("--allow-noinline", r_def.stdout)

        # (2) With --allow-noinline: 0B-stack user __noinline__ passes cleanly and reports callee metadata
        out_ok = self.td / "ptxas_ni_ok.json"
        r_ok = run_diag("ptxas-matrix", str(cu_ni), "--archs", "sm_89", "--allow-noinline", "--out", str(out_ok), check=False)
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        self.assertIn("noinline=1", r_ok.stdout)
        dok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(dok["rows"][0]["noinline_allowed_calls"], 1)
        self.assertIn("phase_a_helper", dok["rows"][0]["noinline_callees"])

        # (3) --allow-noinline-regex mismatch MUST still fail closed
        r_mis = run_diag("ptxas-matrix", str(cu_ni), "--archs", "sm_89", "--allow-noinline-regex", "^other_helper$", check=False)
        self.assertEqual(r_mis.returncode, 1, r_mis.stdout + r_mis.stderr)
        self.assertIn("OUTLINED_CALL(", r_mis.stdout)

        # (4) Anti-bypass: IEEE fdiv slowpath MUST STILL FAIL CLOSED even with --allow-noinline!
        cu_slow = self.td / "ptxas_slow_78.cu"
        cu_slow.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_ieee_div(const float* in, float* out) {\n"
            "    out[threadIdx.x] = in[threadIdx.x] / (in[threadIdx.x + 1] + 0.1f);\n"
            "}\n",
            encoding="utf-8",
        )
        r_sl = run_diag("ptxas-matrix", str(cu_slow), "--archs", "sm_89", "--no-fast-math", "--allow-noinline", check=False)
        self.assertEqual(r_sl.returncode, 1, r_sl.stdout + r_sl.stderr)
        self.assertIn("OUTLINED_CALL(", r_sl.stdout)
        self.assertIn("[slowpath]", r_sl.stdout)

    @unittest.skipUnless(_has_ptxas_backend("sm_100a"), "Requires host nvcc sm_100a+cuobjdump or Docker")
    def test_78c_ptxas_matrix_tcgen05_sm100a_live(self) -> None:
        cu_tm = self.td / "ptxas_tcgen05_78.cu"
        cu_tm.write_text(
            load_fixture("hygiene/hygiene_and_guard/test_78c_ptxas_matrix_tcgen05_sm100a_live.cu"),
            encoding="utf-8",
        )
        r_tm = run_diag("ptxas-matrix", str(cu_tm), "--archs", "sm_100a", check=False)
        self.assertEqual(r_tm.returncode, 0, r_tm.stdout + r_tm.stderr)

    def test_78_ptxas_matrix_elf_noinline_vs_math_slowpath_classification(self) -> None:
        # (5) Clean 8-inst __cuda_sm70_votesync_any micro-thunk using SEL (0 STL/LDL) MUST be filtered cleanly
        from gpu_diag_lib.ptxas_tool import inspect_cubin_sass_metrics
        vote_sass = load_fixture("hygiene/hygiene_and_guard/test_78_ptxas_matrix_elf_noinline_vs_math_slowpa.sass")
        vm = inspect_cubin_sass_metrics(vote_sass)["_Z9k_vote_okPi"]
        self.assertEqual(vm["calls"], 0, vm)
        self.assertEqual(vm["exit_trampolines"], 1, vm)

        # (5b) Blackwell sm_100a tcgen05.alloc/dealloc cold `BPT.TRAP 0x1 ; IMAD.MOV ; RET.REL.NODEC` stub MUST be filtered cleanly
        tmem_sass = load_fixture("hygiene/hygiene_and_guard/test_78_ptxas_matrix_elf_noinline_vs_math_slowpa_02.sass")
        tm = inspect_cubin_sass_metrics(tmem_sass)["_Z12k_tmem_probePj"]
        self.assertEqual(tm["calls"], 0, tm)
        self.assertEqual(tm["exit_trampolines"], 1, tm)

        # (6) Compact ptxas-matrix display MUST surface COMPILE_FAILED + per-arch failures before flooding 12 identical OUTLINED_CALL rows
        ptx_cmp = self.td / "ptxas_compact_78.json"
        rows_cmp = []
        for arch in ("sm_80", "sm_86", "sm_89"):
            for k in range(4):
                rows_cmp.append({
                    "arch": arch, "kernel": f"k_{k}", "regs": 64, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0,
                    "stl": 0, "ldl": 0, "static_smem_bytes": 0, "barriers": 1, "ctas_per_sm": 8, "occupancy_pct": 66.7,
                    "violations": ["OUTLINED_CALL(1:div_slow[slowpath])"],
                })
        rows_cmp.append({
            "arch": "sm_90a", "kernel": "<compile_error>", "regs": 0, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0,
            "stl": 0, "ldl": 0, "static_smem_bytes": 0, "barriers": 0, "ctas_per_sm": 0, "occupancy_pct": 0.0,
            "violations": ["COMPILE_FAILED(rc=255)"],
        })
        rows_cmp.append({
            "arch": "sm_100a", "kernel": "k_0", "regs": 64, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0,
            "stl": 0, "ldl": 0, "static_smem_bytes": 0, "barriers": 1, "ctas_per_sm": 8, "occupancy_pct": 50.0,
            "violations": ["OUTLINED_CALL(1:div_u16[slowpath])"],
        })
        ptx_cmp.write_text(json.dumps({
            "kind": "ptxas_matrix", "source": "fake.cu", "passed": False, "row_count": len(rows_cmp),
            "rows": rows_cmp,
            "failures": ["sm_90a (host_nvcc): COMPILE_FAILED(rc=255) | ptxas error : size of stack frame: 8 bytes"],
        }), encoding="utf-8")
        r_cmp = run_diag("show", str(ptx_cmp))
        self.assertIn("sm_90a", r_cmp.stdout)
        self.assertIn("COMPILE_FAILED(rc=255)", r_cmp.stdout)
        self.assertIn("size of stack frame: 8 bytes", r_cmp.stdout)
        self.assertIn("div_u16[slowpath]", r_cmp.stdout)

    # 81. Antigravity lifecycle hook (agy_triage_guard.py): PreToolUse coverage & 2-edit stop-loss + Stop anti-inaction gates
    def test_81_agy_triage_guard_antigravity_hooks(self) -> None:
        guard = DIAG.parent / "agy_triage_guard.py"
        self.assertTrue(guard.is_file(), f"Missing guard hook script: {guard}")
        art_dir = self.td / "agy_art"
        art_dir.mkdir()
        transcript = self.td / "transcript.jsonl"
        transcript.write_text("", encoding="utf-8")

        def run_hook(payload: dict[str, object], extra_env: dict[str, str] | None = None) -> dict[str, object]:
            p = dict(payload)
            p.setdefault("artifactDirectoryPath", str(art_dir))
            p.setdefault("transcriptPath", str(transcript))
            env = os.environ.copy()
            if extra_env:
                env.update(extra_env)
            res = subprocess.run(
                [sys.executable, str(guard)],
                input=json.dumps(p),
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            return json.loads(res.stdout.strip())

        def append_transcript(step_idx: int, content: str, typ: str = "GENERIC") -> None:
            with transcript.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step_index": step_idx, "type": typ, "content": content}) + "\n")

        # 1) Clean state: Stop allows termination ({})
        self.assertEqual(run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True}), {})

        # 2) Pending triage manifest blocks CUDA edits until check-coverage passes
        mf = self.td / "diag_manifest.json"
        mf.write_text(json.dumps({"kind": "manifest", "findings": []}), encoding="utf-8")
        run_hook({
            "hookEventName": "PostToolUse",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} manifest --out {mf}"}},
        })
        cu = self.td / "kernel_demo.cu"
        cu.write_text(
            "__global__ void k(int* a) { __shared__ int s[32]; s[threadIdx.x] = a[threadIdx.x]; __syncthreads(); a[threadIdx.x] = s[threadIdx.x]; }\n",
            encoding="utf-8",
        )
        d_cov = run_hook({
            "hookEventName": "PreToolUse",
            "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "// edit"}},
        })
        self.assertEqual(d_cov.get("decision"), "deny", d_cov)
        self.assertIn("check-coverage", str(d_cov.get("reason")))

        # Passing check-coverage unblocks edits
        run_hook({
            "hookEventName": "PostToolUse",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} check-coverage {mf} resp.json"}},
        })
        d_ok = run_hook({
            "hookEventName": "PreToolUse",
            "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "// edit 1"}},
        })
        self.assertEqual(d_ok.get("decision"), "allow", d_ok)

        # 3) 2-Edit blind-loop stop-loss blocks 3rd consecutive edit until inspection runs
        for _ in range(2):
            run_hook({
                "hookEventName": "PostToolUse",
                "toolCall": {"name": "edit_file", "args": {"Path": str(cu)}},
            })
        d_loop = run_hook({
            "hookEventName": "PreToolUse",
            "toolCall": {"name": "edit_file", "args": {"Path": str(cu), "Replacement": "// edit 3"}},
        })
        self.assertEqual(d_loop.get("decision"), "deny", d_loop)
        self.assertIn("2-Edit Stop-Loss", str(d_loop.get("reason")))

        # 4) Stop MUST block (decision="continue") while CUDA edit is dirty + __shared__/__syncthreads() lacks faial DRF
        s_blk = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_blk.get("decision"), "continue", s_blk)
        self.assertIn("Unverified CUDA edit", str(s_blk.get("reason")))
        self.assertIn("Unverified __shared__ + __syncthreads()", str(s_blk.get("reason")))

        # Stop MUST yield ({}) when background tasks are still active (fullyIdle=False)
        self.assertEqual(run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": False}), {})

        # 5) Audit EXIT 2 [AUDIT_WARNINGS] blocks Stop even after passing faial
        append_transcript(10, "Faial (all): kernel_demo.cu | PASS | kernels=1")
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 10,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode all -b 128"}},
        })
        append_transcript(11, "EXIT 2 [AUDIT_WARNINGS]: imad_wide_hi=1, mufu_offload=2 (HIGH=1)")
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 11,
            "error": "exit status 2",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} audit --binary ./a.out"}},
        })
        s_aw = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_aw.get("decision"), "continue", s_aw)
        self.assertIn("AUDIT_WARNINGS", str(s_aw.get("reason")))

        # Clean audit (exit 0 without --allow-warnings) clears Stop gate completely
        append_transcript(12, "AUDIT: clean")
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 12,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} audit --binary ./a.out"}},
        })
        self.assertEqual(run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True}), {})

        # 6) Order-invariant runtime DRF fallback: edit -> sanitize PASS -> faial FAIAL_DRF_REJECTED -> Stop allows ({})
        run_hook({"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu)}}})
        append_transcript(13, "Compute-Sanitizer (4-tool): PASS")
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 13,
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} sanitize -- ./a.out"}},
        })
        append_transcript(
            14,
            "Faial (all): kernel_demo.cu | FAIL (2 failure(s)) | kernels=0\n"
            "  [FAIL] FAIAL_DRF_REJECTED: k_moe (pointer-from-memory, at kernel_demo.cu:10)\n"
            "  [FAIL] FAIAL_COST_BC_DROPPED_KERNEL: faial-cost returned kernels: []",
        )
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 14,
            "error": "exit status 1",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode all -b 128"}},
        })
        self.assertEqual(run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True}), {})

        # 7) Anti-bypass: real FAIAL_DRF_RACE must NEVER be waived by sanitize PASS
        append_transcript(
            15,
            "Faial (all): kernel_demo.cu | FAIL (1 failure(s)) | kernels=1\n"
            "  [FAIL] FAIAL_DRF_RACE(rc=0): k_moe [CIDI] kernel_demo.cu:10",
        )
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 15,
            "error": "exit status 1",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode all -b 128"}},
        })
        s_race = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_race.get("decision"), "continue", s_race)
        self.assertIn("FAIAL_DRF_RACE", str(s_race.get("reason")))

        # 8) Editing CUDA again resets sanitize_ok so stale sanitize cannot exempt future FAIAL_DRF_REJECTED
        run_hook({"hookEventName": "PostToolUse", "toolCall": {"name": "edit_file", "args": {"Path": str(cu)}}})
        append_transcript(
            16,
            "Faial (all): kernel_demo.cu | FAIL (1 failure(s)) | kernels=0\n"
            "  [FAIL] FAIAL_DRF_REJECTED: k_moe (pointer-from-memory, at kernel_demo.cu:10)",
        )
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 16,
            "error": "exit status 1",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode all -b 128"}},
        })
        s_stale = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_stale.get("decision"), "continue", s_stale)

        # 9) Actionable `-p <var>=<val>` hint surfaced on Stop for `undefined variable: N / head_dim`
        append_transcript(
            17,
            "Faial (ua): kernel_demo.cu | FAIL (2 failure(s)) | kernels=1\n"
            "  [FAIL] FAIAL_COST_UA_WARNING: WARNING: UA: could not simulate cost 8 * tid * N: undefined variable: N\n"
            "  [FAIL] FAIAL_COST_UA_WARNING: WARNING: UA: could not simulate cost 4 * tid * head_dim: undefined variable: head_dim",
        )
        run_hook({
            "hookEventName": "PostToolUse",
            "stepIdx": 17,
            "error": "exit status 1",
            "toolCall": {"name": "run_command", "args": {"CommandLine": f"python3 {DIAG} faial {cu} --mode ua -b 128"}},
        })
        s_undef = run_hook({"hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL", "fullyIdle": True})
        self.assertEqual(s_undef.get("decision"), "continue", s_undef)
        self.assertIn("-p N=4096", str(s_undef.get("reason")))
        self.assertIn("-p head_dim=128", str(s_undef.get("reason")))

    def test_95_hygiene_ast_ptx_if_constexpr_smem_and_runtime_guards(self) -> None:
        """Verify SYNC-01 (ldmatrix/wgmma/st.async/cp.async.commit_group), NVCC-01 (23 fixtures), SMEM-03/04, and MEM-03..05/MATH-02/GRAPH-01."""
        from gpu_diag_lib.if_constexpr_ast import find_unbraced_if_constexpr_lines

        # NVCC-01: all 23 self-test fixtures (12 bad + 11 good)
        cases = json.loads(load_fixture("hygiene/hygiene_and_guard/test_95_if_constexpr_cases.json"))
        for idx, case in enumerate(cases["bad"]):
            self.assertEqual(len(find_unbraced_if_constexpr_lines(case)), 1, f"bad[{idx}]: {case!r}")
        for idx, case in enumerate(cases["good"]):
            self.assertEqual(find_unbraced_if_constexpr_lines(case), [], f"good[{idx}]: {case!r}")

        # Combined CLI hygiene negative/positive test covering SYNC-01, NVCC-01, SMEM-03/04, MEM-03..05, MATH-02, GRAPH-01
        bad_cu = write_fixture(
            self.td,
            "hygiene/hygiene_and_guard/test_95_hygiene_ast_runtime_bad.cu",
            "bad_ast_runtime.cu",
        )
        hy_bad_p = self.td / "hy_bad_ast_runtime.json"
        r_bad = run_diag("hygiene", str(bad_cu), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(hy_bad_p), check=False)
        self.assertEqual(r_bad.returncode, 1, r_bad.stdout + r_bad.stderr)
        hy_bad = json.loads(hy_bad_p.read_text(encoding="utf-8"))
        bad_rules = {v["rule"] for v in hy_bad["violations"]}
        for expected in (
            "SYNC-01_INLINE_PTX_NO_VOLATILE_OR_MEM_CLOBBER",
            "NVCC-01_UNBRACED_IF_CONSTEXPR_LOOP",
            "SMEM-03_CVTA_BITOP_SMEM_MISALIGN",
            "SMEM-04_UINTPTR_SHARED_DROP",
            "MEM-03_CUDAFREE_ON_MALLOC_ASYNC",
            "MEM-04_LDG_ON_MUTABLE_BUFFER",
            "MEM-05_MAX_DYN_SMEM_LOWERED_OR_UNCHECKED",
            "MATH-02_FP16_INF_BITWISE_OR",
            "GRAPH-01_EXEC_UPDATE_UNKEYED",
        ):
            self.assertIn(expected, bad_rules, f"Missing {expected} in {sorted(bad_rules)}")

        # Clean counterparts must pass with 0 violations
        good_cu = write_fixture(
            self.td,
            "hygiene/hygiene_and_guard/test_95_hygiene_ast_runtime_good.cu",
            "good_ast_runtime.cu",
        )
        hy_good_p = self.td / "hy_good_ast_runtime.json"
        r_good = run_diag("hygiene", str(good_cu), "--strict", "--no-dup-check", "--no-dead-helpers", "--out", str(hy_good_p), check=False)
        self.assertEqual(r_good.returncode, 0, r_good.stdout + r_good.stderr)
        hy_good = json.loads(hy_good_p.read_text(encoding="utf-8"))
        self.assertEqual(hy_good["violations"], [], hy_good["violations"])

    def test_96_ptxas_flags_hazards_elf_diff_and_sass_audit(self) -> None:
        """Verify ptxas arch flags (`-gencode`), `C7512..C7520` detection, ELF64 SHA-256 diff, and `sass_audit.py` extended opcodes."""
        import importlib.util
        import struct
        from pathlib import Path

        from gpu_diag_lib import ptxas_tool

        # Single-pass -gencode for a/f suffixes, plain -arch for standard SMs
        self.assertEqual(ptxas_tool.nvcc_arch_flags("sm_90a"), ["-gencode=arch=compute_90a,code=sm_90a"])
        self.assertEqual(ptxas_tool.nvcc_arch_flags("sm_120f"), ["-gencode=arch=compute_120f,code=sm_120f"])
        self.assertEqual(ptxas_tool.nvcc_arch_flags("sm_89"), ["-arch=sm_89"])

        # C7512..C7520 hazard detection in ptxas stderr
        _entries, warns = ptxas_tool.parse_ptxas_stderr(
            "ptxas warning : C7515: potential hazard on wgmma register operand\n"
            "ptxas info    : C7520: barrier hazard\n"
        )
        self.assertEqual(ptxas_tool.detect_ptxas_hazard_codes(warns), ["C7515", "C7520"])

        # ELF64 .text.* / .nv.constant* SHA-256 section diff on synthetic minimal cubins
        def _make_min_cubin(path: Path, text_payload: bytes, sec_name: bytes) -> None:
            shstr = b"\x00.shstrtab\x00" + sec_name + b"\x00"
            ehdr_sz = 64
            shstr_off = ehdr_sz
            text_off = shstr_off + len(shstr)
            sh_off = text_off + len(text_payload)
            ehdr = bytearray(ehdr_sz)
            ehdr[0:4] = b"\x7fELF"
            ehdr[4] = 2  # ELF64
            ehdr[5] = 1  # little-endian
            struct.pack_into("<Q", ehdr, 40, sh_off)
            struct.pack_into("<HHH", ehdr, 58, 64, 3, 1)  # shentsize=64, shnum=3, shstrndx=1
            sh0 = b"\x00" * 64
            sh1 = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)
            sh2 = struct.pack("<IIQQQQIIQQ", 1 + len(b".shstrtab\x00"), 1, 0, 0, text_off, len(text_payload), 0, 0, 16, 0)
            path.write_bytes(bytes(ehdr) + shstr + text_payload + sh0 + sh1 + sh2)

        cb_a = self.td / "a.cubin"
        cb_b = self.td / "b.cubin"
        cb_c = self.td / "c.cubin"
        _make_min_cubin(cb_a, b"\x01\x02\x03\x04", b".text._INTERNAL_deadbeef_1_k_demo")
        _make_min_cubin(cb_b, b"\x01\x02\x03\x04", b".text._INTERNAL_cafebabe_2_k_demo")
        _make_min_cubin(cb_c, b"\x01\x02\x03\x05", b".text._INTERNAL_cafebabe_2_k_demo")
        diff_eq = ptxas_tool.elf_section_sha256_diff(cb_a, cb_b)
        self.assertTrue(diff_eq["identical"], diff_eq)
        self.assertEqual(diff_eq["diff_sections"], 0)
        diff_neq = ptxas_tool.elf_section_sha256_diff(cb_a, cb_c)
        self.assertFalse(diff_neq["identical"], diff_neq)
        self.assertEqual(diff_neq["diff_sections"], 2)

        # sass_audit.py extended opcode counters & warnings
        sa_path = Path(__file__).resolve().parents[4] / "cuda-core-opt" / "scripts" / "sass_audit.py"
        if sa_path.is_file():
            spec = importlib.util.spec_from_file_location("sass_audit_mod", sa_path)
            assert spec is not None and spec.loader is not None
            sa_mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = sa_mod
            spec.loader.exec_module(sa_mod)
            sample = load_fixture("hygiene/hygiene_and_guard/test_96_sass_audit_extended_opcodes.sass")
            auds = sa_mod.parse_cuobjdump(sample)
            self.assertEqual(len(auds), 1)
            a0 = auds[0]
            self.assertEqual(a0.calls, 1)
            self.assertEqual(a0.warpsync, 1)
            self.assertEqual(a0.ldsm_t, 1)
            self.assertEqual(a0.stsm, 1)
            self.assertEqual(a0.bmma, 1)
            self.assertEqual(a0.wgmma, 1)
            self.assertEqual(a0.mufu, 1)
            self.assertEqual(a0.f2i_i2f, 1)
            self.assertEqual(a0.imad_wide_hi, 1)
            self.assertEqual(a0.div_ldc, 1)
            self.assertEqual(a0.fp64, 1)
            self.assertEqual(a0.sts_u8, 1)
            self.assertEqual(a0.ldg_u16, 5)
            w_joined = " ".join(a0.warnings)
            for tag in ("CALL=1", "LDG.U16_STORM=5", "STS.U8_BANK=1", "DIV_LDC=1", "FP64=1"):
                self.assertIn(tag, w_joined, a0.warnings)
