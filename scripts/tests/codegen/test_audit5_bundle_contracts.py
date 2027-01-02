"""Regression tests for Audit #5 bundle contracts (norm_rot_quant routing, linear CgArgs bindings, int4_g128/q8_0 M=1, host SVD/guards)."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_abi_gen import (  # noqa: E402
    render_cg_codec_abi_h,
    render_cg_codec_table_c,
    render_cg_cpu_exec_sources,
)
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_pipeline_api import render_cg_pipeline_exec_c  # noqa: E402


class Audit5BundleContractsTests(unittest.TestCase):
    def test_01_heterogeneous_norm_rot_quant_respects_weight_basis(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_a5_norm_") as td:
            out = Path(td) / "b_het"
            emit_multirung_bundle(
                out_dir=out,
                rungs="r2b_ada",
                profile="llm_dense",
                weight_quants=["int4_g128", "fq2"],
                variants="1",
                verify=False,
            )
            pe = (out / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
            self.assertIn("#define CG_PIPE_HAS_NORM_QUANT 1", pe)
            self.assertIn("#define CG_PIPE_HAS_NORM_ROT_QUANT 1", pe)
            self.assertIn("#define CG_PIPE_PROJ_DEFAULT_BASIS_FWHT 0", pe)
            self.assertIn("int want_rot = (target_basis_id == 1u) || (!target_is_typed && CG_PIPE_PROJ_DEFAULT_BASIS_FWHT);", pe)
            self.assertIn("w->w_qkv.basis_id, (w->w_qkv.codec_id != 0u) ? 1 : 0", pe)
            self.assertIn("w->w_ffn.basis_id, (w->w_ffn.codec_id != 0u) ? 1 : 0", pe)

    def test_02_all_previously_unbound_linear_wrappers_bind_100pct_and_fail_closed(self) -> None:
        quants = [
            "int4_g128", "q8_0", "nf4", "q2_0", "q4_1", "mxfp6_e2m3", "mxint8",
            "trellis_2b", "trellis_4b", "trellis_8b_pair", "int8_g64", "sym64_12b",
            "lut16", "vq2d", "sym64_16b",
        ]
        with tempfile.TemporaryDirectory(prefix="cg_a5_bind_") as td:
            out = Path(td) / "b_15"
            emit_multirung_bundle(
                out_dir=out,
                rungs="r2b_ada",
                profile="llm_dense",
                weight_quants=quants,
                variants="1",
                verify=False,
            )
            hdr = (out / "common" / "cg_pipeline_api.h").read_text(encoding="utf-8")
            pe = (out / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")

            structs = {
                m.group(1): re.findall(r"\b(\w+)\s*;", m.group(2))
                for m in re.finditer(r"typedef struct\s+CgArgs_(\w+)\s*\{(.*?)\}\s*CgArgs_\1;", hdr, re.DOTALL)
            }
            wrappers = list(re.finditer(r"static int32_t cg_pipe_linear_call_(\w+)\([^)]*\)\s*\{(.*?)\n\}", pe, re.DOTALL))
            self.assertGreaterEqual(len(wrappers), 28)
            for wm in wrappers:
                rname, body = wm.group(1), wm.group(2)
                assigned = set(re.findall(r"la\.(\w+)\s*=", body))
                unbound = [f for f in structs[rname] if f not in assigned]
                self.assertEqual(unbound, [], f"CgArgs_{rname} has unbound fields: {unbound}")

            # BUG-5.3: int4_g128 M=1 decode prefers w->aux_ptr over w->scales_ptr.
            m_dec = re.search(r"static int32_t cg_pipe_linear_call_proj_decode\(.*?\n\}", pe, re.DOTALL)
            self.assertIsNotNone(m_dec)
            self.assertIn("la.w_scales_f16 = (w->aux_ptr != 0u ? w->aux_ptr : w->scales_ptr);", m_dec.group(0))

            # BUG-5.4: q8_0 (case 105u) checks y->dtype_id == CG_DTYPE_FP32 before decode dispatch.
            m_q8 = re.search(r"case 105u:\s*\{(.*?)\n\s*\}", pe, re.DOTALL)
            self.assertIsNotNone(m_q8)
            self.assertIn("y->dtype_id == CG_DTYPE_FP32", m_q8.group(1))

            # Planar vs AoS dispatch guard at M=1 (nf4 case 15u): scales_ptr == 0u routes AoS decode.
            m_nf4 = re.search(r"case 15u:\s*\{(.*?)\n\s*\}", pe, re.DOTALL)
            self.assertIsNotNone(m_nf4)
            self.assertIn("w->scales_ptr == 0u", m_nf4.group(1))

            # Fail-closed generator assertion rejects any unknown kernel param in CgArgs.
            bad_roles = {
                "proj_decode_int8_row": {
                    "op": "gemv",
                    "weight_codec": "int8_row",
                    "codec_id": 18,
                    "c_abi_params": [
                        {"name": "w_u4", "c_type": "const uint4*", "kind": "dev_ptr", "ptr_depth": 1},
                        {"name": "unmapped_mystery_ptr", "c_type": "const void*", "kind": "dev_ptr", "ptr_depth": 1},
                        {"name": "d_out", "c_type": "float*", "kind": "dev_ptr", "ptr_depth": 1},
                    ],
                }
            }
            with self.assertRaisesRegex(ValueError, "Unbound CgArgs_proj_decode_int8_row"):
                render_cg_pipeline_exec_c(roles_spec=bad_roles)

    def test_03_host_linear_exec_svd_parity_and_fail_closed_guards(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            self.skipTest("No host C11 compiler found")
        with tempfile.TemporaryDirectory(prefix="cg_a5_host_") as td:
            p = Path(td)
            (p / "cg_codec_abi.h").write_text(render_cg_codec_abi_h(), encoding="utf-8")
            (p / "cg_codec_table.c").write_text(render_cg_codec_table_c(), encoding="utf-8")
            cpu_srcs = render_cg_cpu_exec_sources()
            for name, src in cpu_srcs.items():
                (p / name).write_text(src, encoding="utf-8")
            driver = p / "probe_host.c"
            driver.write_text(
                r"""
#include "cg_codec_abi.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static char g_last_err[256];
void cg_runtime_set_last_error(const char* msg) {
    if (!msg) g_last_err[0] = '\0';
    else { strncpy(g_last_err, msg, sizeof(g_last_err) - 1); g_last_err[sizeof(g_last_err) - 1] = '\0'; }
}
int32_t cg_cpu_avx2_available_tu(void) { return 0; }
int32_t cg_cpu_avx512_available_tu(void) { return 0; }
int32_t cg_cpu_neon_available_tu(void) { return 0; }
int32_t cg_cpu_dot_u4_s8_avx2(const uint8_t* a, const int8_t* b, int32_t k) { (void)a; (void)b; (void)k; return 0; }
int32_t cg_cpu_dot_u8_s8_avx2(const uint8_t* a, const int8_t* b, int32_t k) { (void)a; (void)b; (void)k; return 0; }
int32_t cg_cpu_dot_s8_s8_avx2(const int8_t* a, const int8_t* b, int32_t k) { (void)a; (void)b; (void)k; return 0; }
int32_t cg_cpu_dot_u4_s8_avx512(const uint8_t* a, const int8_t* b, int32_t k) { (void)a; (void)b; (void)k; return 0; }
int32_t cg_cpu_dot_u8_s8_avx512(const uint8_t* a, const int8_t* b, int32_t k) { (void)a; (void)b; (void)k; return 0; }
int32_t cg_cpu_dot_s8_s8_avx512(const int8_t* a, const int8_t* b, int32_t k) { (void)a; (void)b; (void)k; return 0; }
int32_t cg_cpu_dot_u4_s8_neon(const uint8_t* a, const int8_t* b, int32_t k) { (void)a; (void)b; (void)k; return 0; }
int32_t cg_cpu_dot_u8_s8_neon(const uint8_t* a, const int8_t* b, int32_t k) { (void)a; (void)b; (void)k; return 0; }
int32_t cg_cpu_dot_s8_s8_neon(const int8_t* a, const int8_t* b, int32_t k) { (void)a; (void)b; (void)k; return 0; }

int main(void) {
    enum { N = 16, K = 128, R = 16 };
    int8_t w_i8[N * K];
    uint16_t w_sc_f16[N];
    int8_t x_i8[K];
    float x_sc = 0.05f;
    int8_t u_i8[N * R], v_i8[R * K];
    float u_sc[N], v_sc[R], y_out[N];
    for (int i = 0; i < K; ++i) x_i8[i] = (int8_t)((i % 19) - 9);
    for (int n = 0; n < N; ++n) {
        w_sc_f16[n] = 0x3C00u; /* 1.0f in f16 */
        u_sc[n] = 0.02f + 0.005f * (float)(n & 3);
        for (int k = 0; k < K; ++k) w_i8[n * K + k] = (int8_t)(((n * 7 + k * 3) % 21) - 10);
        for (int r = 0; r < R; ++r) u_i8[n * R + r] = (int8_t)(((n + r * 5) % 15) - 7);
    }
    for (int r = 0; r < R; ++r) {
        v_sc[r] = 0.03f + 0.002f * (float)r;
        for (int k = 0; k < K; ++k) v_i8[r * K + k] = (int8_t)(((r * 11 + k) % 17) - 8);
    }

    CgActDesc x = {0}, y = {0};
    CgWeightDesc w = {0};
    CgLinearOpts opts = {0};
    x.struct_size = sizeof(x); x.abi_version = CG_CODEC_ABI_VERSION;
    x.dtype_id = CG_DTYPE_I8_ROW_F32; x.basis_id = CG_BASIS_NONE; x.m_tokens = 1; x.dim = K;
    x.data_ptr = (uint64_t)(uintptr_t)x_i8; x.scales_ptr = (uint64_t)(uintptr_t)&x_sc;
    y.struct_size = sizeof(y); y.abi_version = CG_CODEC_ABI_VERSION;
    y.dtype_id = CG_DTYPE_FP32; y.basis_id = CG_BASIS_NONE; y.m_tokens = 1; y.dim = N;
    y.data_ptr = (uint64_t)(uintptr_t)y_out;
    w.struct_size = sizeof(w); w.abi_version = CG_CODEC_ABI_VERSION;
    w.codec_id = 18u; w.basis_id = CG_BASIS_NONE; w.scale_fmt = CG_SCALE_FMT_F16; w.n_rows = N; w.k_cols = K;
    w.data_ptr = (uint64_t)(uintptr_t)w_i8; w.scales_ptr = (uint64_t)(uintptr_t)w_sc_f16;
    opts.struct_size = sizeof(opts); opts.abi_version = CG_CODEC_ABI_VERSION; opts.mix_scale = 0.5f;

    /* 1. Positive SVD residual parity */
    w.svd_rank = R;
    w.svd_u_ptr = (uint64_t)(uintptr_t)u_i8; w.svd_u_scales_ptr = (uint64_t)(uintptr_t)u_sc;
    w.svd_v_ptr = (uint64_t)(uintptr_t)v_i8; w.svd_v_scales_ptr = (uint64_t)(uintptr_t)v_sc;
    if (cg_linear_exec_host(&x, &w, NULL, &y, &opts) != CG_ERR_OK) return 1;
    for (int n = 0; n < N; ++n) {
        double base = 0.0;
        for (int k = 0; k < K; ++k) base += (double)w_i8[n * K + k] * (double)x_i8[k];
        base *= (double)x_sc;
        double svd = 0.0;
        for (int r = 0; r < R; ++r) {
            double z = 0.0;
            for (int k = 0; k < K; ++k) z += (double)v_i8[r * K + k] * (double)x_i8[k];
            z *= (double)x_sc * (double)v_sc[r];
            svd += (double)u_i8[n * R + r] * z;
        }
        svd *= (double)u_sc[n];
        double ref = base + 0.5 * svd;
        if (fabs((double)y_out[n] - ref) > 1e-4) {
            fprintf(stderr, "SVD_ERR n=%d got=%f ref=%f\n", n, y_out[n], ref);
            return 2;
        }
    }

    /* 2. Negative fail-closed checks */
    w.svd_u_ptr = 0u;
    if (cg_linear_exec_host(&x, &w, NULL, &y, &opts) != CG_ERR_INVALID_ARG) return 3;
    w.svd_u_ptr = (uint64_t)(uintptr_t)u_i8;
    w.svd_rank = 8;
    if (cg_linear_exec_host(&x, &w, NULL, &y, &opts) != CG_ERR_INVALID_ARG) return 4;
    w.svd_rank = 0;
    w.basis_id = CG_BASIS_FWHT_128;
    if (cg_linear_exec_host(&x, &w, NULL, &y, &opts) != CG_ERR_BASIS_MISMATCH) return 5;
    w.basis_id = CG_BASIS_NONE;
    w.keeper_cols = 16;
    if (cg_linear_exec_host(&x, &w, NULL, &y, &opts) != CG_ERR_NOT_IMPLEMENTED) return 6;
    w.keeper_cols = 0;
    opts.mix_scale = NAN;
    if (cg_linear_exec_host(&x, &w, NULL, &y, &opts) != CG_ERR_INVALID_ARG) return 7;
    opts.mix_scale = INFINITY;
    if (cg_linear_exec_host(&x, &w, NULL, &y, &opts) != CG_ERR_INVALID_ARG) return 8;
    return 0;
}
""",
                encoding="utf-8",
            )
            comp = subprocess.run(
                [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{p}", str(driver), str(p / "cg_codec_table.c"), str(p / "cg_cpu_exec_scalar.c"), "-lm", "-o", str(p / "probe_host")],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(p / "probe_host")], text=True, capture_output=True, check=False)
            self.assertEqual(run.returncode, 0, f"rc={run.returncode} stderr={run.stderr}")

    def test_04_plan_layer_buffers_covers_q_dim_and_paged_kv_slots(self) -> None:
        """Audit #9 (BUG-9.2): cg_plan_layer_buffers sizes ping/pong/act_q for q_dim and kv_b1 for paged slots."""
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            self.skipTest("host C compiler not available")
        with tempfile.TemporaryDirectory(prefix="cg_a9_plan_") as td:
            bdir = Path(td) / "b_dense"
            emit_multirung_bundle(out_dir=bdir, rungs="r2b_ada", profile="llm_dense", variants="1", verify=False)
            common = bdir / "common"
            drv = Path(td) / "plan_probe.c"
            exe = Path(td) / "plan_probe"
            drv.write_text(
                r"""
#include "cg_pipeline_api.h"
#include <assert.h>
#include <string.h>

int main(void) {
    CgModelGeom m;
    CgBatchGeom b;
    CgBufferPlan p;
    memset(&m, 0, sizeof(m));
    memset(&b, 0, sizeof(b));
    m.hidden_size = 128;
    m.intermediate_size = 128;
    m.vocab_size = 256;
    m.n_q_heads = 4;      /* q_dim = 512 > hidden_size (128) */
    m.n_kv_heads = 2;     /* kv_dim = 256 > hidden_size (128) */
    m.head_dim = 128;
    m.n_layers = 1;
    m.page_tokens = 32;
    m.max_pages_per_layer = 8; /* 256 paged slots > max_seq_len (64) */
    m.kv_page_bytes = 4096;
    m.resid_elem_bytes = 2;

    b.max_prefill_tokens = 4;
    b.max_decode_batch = 1;
    b.max_verify_tokens = 2;
    b.max_seq_len = 64;
    b.max_split_k = 1;
    b.max_split_kv = 2;

    assert(cg_plan_layer_buffers(&m, &b, &p) == 0 && p.valid == 1);
    assert(p.scratch_ping_bytes >= 4u * 512u * 2u);
    assert(p.scratch_pong_bytes >= 4u * 512u * 2u);
    assert(p.act_q_bytes >= 4u * 512u);
    assert(p.act_scale_bytes >= 4u * (512u / 128u) * 4u);
    assert(p.kv_b1_bytes_per_layer >= 2u * (128u / 32u) * 256u * 4u);
    return 0;
}
""",
                encoding="utf-8",
            )
            comp = subprocess.run(
                [
                    cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-I{common}",
                    str(drv),
                    str(common / "cg_runtime_loader.c"),
                    str(common / "cg_pipeline_exec.c"),
                    str(common / "cg_codec_table.c"),
                    str(common / "cg_requant_table.c"),
                    str(common / "cg_requant_plan.c"),
                    str(common / "cg_moe_mixed_exec.c"),
                    str(common / "cg_requant_exec.c"),
                    str(common / "cg_cpu_exec_scalar.c"),
                    str(common / "cg_cpu_exec_avx2.c"),
                    str(common / "cg_cpu_exec_avx512.c"),
                    str(common / "cg_cpu_exec_neon.c"),
                    "-ldl", "-lm", "-o", str(exe),
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe)], text=True, capture_output=True, check=False)
            self.assertEqual(run.returncode, 0, f"rc={run.returncode} stderr={run.stderr}")


if __name__ == "__main__":
    unittest.main()
