"""Contract tests for ABI schema SSoT, weight codec registry, SYAV unit fix, and C11 codec/requant tables."""
from __future__ import annotations

import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

EXPECTED_STRUCT_SIZES: dict[str, int] = {
    "CgWeightDesc": 192,
    "CgActDesc": 80,
    "CgCodecInfo": 64,
    "CgWeightLayoutBytes": 104,
    "CgLinearOpts": 32,
    "CgRequantEdgeInfo": 40,
    "CgRequantDesc": 120,
    "CgRequantWorkspaceReq": 48,
    "CgRequantStats": 64,
    "CgHessianView": 88,
    "CgTensorCodecCost": 40,
    "CgTensorSensitivity": 48,
    "CgPlanBudget": 32,
    "CgTensorCodecChoice": 32,
}

EXPECTED_REQUANT_CLASSES = (
    "LOSSLESS_REPACK",
    "ZERO_REPACK_PEEL",
    "NEAR_LOSSLESS_REPACK",
    "SAFE_DOWNQUANT",
    "LOSSY_TRANSCODE",
    "REDUNDANT_UPQUANT",
    "ENTROPY_LOSSLESS",
)

MULTI_RATE_CATALOG_FAMILIES: dict[str, tuple[str, ...]] = {
    "exl3_half_mcg": (
        "exl3_half_mcg_1p5b",
        "exl3_half_mcg_2p5b",
        "exl3_half_mcg_3p5b",
        "exl3_half_mcg_4p5b",
    ),
    "exl3_half_mul1": (
        "exl3_half_mul1_1p5b",
        "exl3_half_mul1_2p5b",
        "exl3_half_mul1_3p5b",
        "exl3_half_mul1_4p5b",
    ),
}

C_LAYOUT_AND_LOOKUP_MAIN = r"""
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include "cg_codec_abi.h"
#include "cg_requant_abi.h"

int main(void) {
    assert(offsetof(CgWeightDesc, struct_size) == 0u && offsetof(CgWeightDesc, abi_version) == 4u);
    assert(offsetof(CgActDesc, struct_size) == 0u && offsetof(CgActDesc, abi_version) == 4u);
    assert(offsetof(CgCodecInfo, struct_size) == 0u && offsetof(CgCodecInfo, abi_version) == 4u);
    assert(offsetof(CgWeightLayoutBytes, struct_size) == 0u && offsetof(CgWeightLayoutBytes, abi_version) == 4u);
    assert(offsetof(CgLinearOpts, struct_size) == 0u && offsetof(CgLinearOpts, abi_version) == 4u);
    assert(offsetof(CgRequantEdgeInfo, struct_size) == 0u && offsetof(CgRequantEdgeInfo, abi_version) == 4u);
    assert(offsetof(CgRequantDesc, struct_size) == 0u && offsetof(CgRequantDesc, abi_version) == 4u);
    assert(offsetof(CgRequantWorkspaceReq, struct_size) == 0u && offsetof(CgRequantWorkspaceReq, abi_version) == 4u);
    assert(offsetof(CgRequantStats, struct_size) == 0u && offsetof(CgRequantStats, abi_version) == 4u);
    assert(offsetof(CgHessianView, struct_size) == 0u && offsetof(CgHessianView, abi_version) == 4u);
    assert(offsetof(CgTensorCodecCost, struct_size) == 0u && offsetof(CgTensorCodecCost, abi_version) == 4u);
    assert(offsetof(CgTensorSensitivity, struct_size) == 0u && offsetof(CgTensorSensitivity, abi_version) == 4u);
    assert(offsetof(CgPlanBudget, struct_size) == 0u && offsetof(CgPlanBudget, abi_version) == 4u);
    assert(offsetof(CgTensorCodecChoice, struct_size) == 0u && offsetof(CgTensorCodecChoice, abi_version) == 4u);

    assert(cg_codec_from_name(NULL) == 0u);
    assert(cg_codec_from_name("does_not_exist") == 0u);
    assert(cg_codec_to_name(0u) == NULL);
    assert(cg_codec_to_name(255u) == NULL);

    const char* sample_names[] = {
        "fp32", "fp16", "bf16", "ozaki2_soa", "bf16_tca_tbe", "fp8_e4m3_tca_tbe",
        "fp8_e4m3_b128", "nvfp4", "int8", "int8_row", "int4_g128",
        "fq0p5", "fq2", "fq3", "fq6", "fitq_t2", "fitq_t2p5", "fitq_t3",
        "exl3_half_mcg_2p5b", "exl3_half_mul1_4p5b", "q4_0", "q6_k", "tq1_0", "tq2_0", "trit5",
        "leech24_g24_2b", "bmf_nanoquant_0p5b", "w4a4_keeper", "prog23_q2", "prog23_q3",
        "int6_g128_peel", "int7_g128_peel", "w8_w4_ksplit_7p125b", "w8_fp4_ksplit_7p5b"
    };
    size_t n_samples = sizeof(sample_names) / sizeof(sample_names[0]);
    for (size_t i = 0; i < n_samples; ++i) {
        uint32_t cid = cg_codec_from_name(sample_names[i]);
        assert(cid >= 1u && cid <= 255u);
        assert(strcmp(cg_codec_to_name(cid), sample_names[i]) == 0);
        CgCodecInfo info;
        memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        info.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_codec_query(cid, &info) == CG_ERR_OK);
        assert(info.codec_id == cid);
        assert(info.bpw_x1000 > 0u);
        assert(info.block_elems > 0 && info.block_bytes > 0);
    }

    CgCodecInfo bad_info;
    memset(&bad_info, 0, sizeof(bad_info));
    bad_info.struct_size = (uint32_t)sizeof(bad_info);
    bad_info.abi_version = 99u;
    assert(cg_codec_query(cg_codec_from_name("int4_g128"), &bad_info) == CG_ERR_ABI_MISMATCH);
    bad_info.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_codec_query(0u, &bad_info) == CG_ERR_INVALID_CODEC);
    assert(cg_codec_query(cg_codec_from_name("int4_g128"), NULL) == CG_ERR_INVALID_ARG);

    CgWeightDesc wdesc;
    CgWeightLayoutBytes lbytes;
    memset(&wdesc, 0, sizeof(wdesc));
    memset(&lbytes, 0, sizeof(lbytes));
    wdesc.struct_size = (uint32_t)sizeof(wdesc);
    wdesc.abi_version = CG_CODEC_ABI_VERSION;
    wdesc.codec_id = cg_codec_from_name("int4_g128");
    wdesc.layout_id = CG_LAYOUT_DEFAULT;
    wdesc.basis_id = CG_BASIS_FWHT_128;
    wdesc.scale_fmt = CG_SCALE_FMT_UE8M7;
    wdesc.n_rows = 4096;
    wdesc.k_cols = 4096;
    wdesc.group_size = 128;
    wdesc.svd_rank = 32;
    wdesc.keeper_cols = 128;
    lbytes.struct_size = (uint32_t)sizeof(lbytes);
    lbytes.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_OK);
    assert(lbytes.data_bytes >= (uint64_t)4096 * (uint64_t)4096 / 2u);
    assert(lbytes.svd_u_bytes > 0u && lbytes.svd_v_bytes > 0u);
    assert(lbytes.svd_u_scales_bytes > 0u && lbytes.svd_v_scales_bytes > 0u);
    assert(lbytes.keeper_w_bytes > 0u && lbytes.keeper_idx_bytes > 0u && lbytes.keeper_scales_bytes > 0u);

    wdesc.abi_version = 99u;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_ABI_MISMATCH);
    wdesc.abi_version = CG_CODEC_ABI_VERSION;
    wdesc.struct_size = 16u;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_ABI_MISMATCH);
    wdesc.struct_size = (uint32_t)sizeof(wdesc);
    wdesc.k_cols = 130;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    wdesc.n_rows = 0;
    wdesc.k_cols = 128;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    wdesc.codec_id = cg_codec_from_name("fp32");
    wdesc.n_rows = INT_MAX;
    wdesc.k_cols = INT_MAX;
    wdesc.svd_rank = 0;
    wdesc.keeper_cols = 0;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_OVERFLOW);
    wdesc.codec_id = 0u;
    wdesc.n_rows = 128;
    wdesc.k_cols = 128;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_CODEC);

    printf("LAYOUT_AND_LOOKUP_PASSED\n");
    return 0;
}
"""

C_CLASSIFY_MAIN = r"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "cg_codec_abi.h"
#include "cg_requant_abi.h"

int main(void) {
    CgRequantEdgeInfo edge;
    memset(&edge, 0, sizeof(edge));
    edge.struct_size = (uint32_t)sizeof(edge);
    edge.abi_version = CG_CODEC_ABI_VERSION;

    /* 1. ENTROPY_LOSSLESS bidirectional */
    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("bf16_tca_tbe"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_TCA_TBE, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_ENTROPY_LOSSLESS && edge.fast_path_available == 1u && edge.needs_hessian == 0u);
    assert(cg_requant_classify(cg_codec_from_name("bf16_tca_tbe"), cg_codec_from_name("bf16"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_TCA_TBE, CG_LAYOUT_ROW_MAJOR, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_ENTROPY_LOSSLESS);
    assert(cg_requant_classify(cg_codec_from_name("fp8_e4m3_b128"), cg_codec_from_name("fp8_e4m3_tca_tbe"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_TCA_TBE, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_ENTROPY_LOSSLESS);
    assert(cg_requant_classify(cg_codec_from_name("fp8_e4m3_tca_tbe"), cg_codec_from_name("fp8_e4m3_b128"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_TCA_TBE, CG_LAYOUT_ROW_MAJOR, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_ENTROPY_LOSSLESS);

    /* 2. LOSSLESS_REPACK + IDEMPOTENT_COPY */
    assert(cg_requant_classify(cg_codec_from_name("int4_g128"), cg_codec_from_name("int4_g128"),
                               CG_BASIS_FWHT_128, CG_BASIS_FWHT_128, CG_LAYOUT_FLAT_K16B, CG_LAYOUT_FLAT_K16B, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_LOSSLESS_REPACK);
    assert((edge.edge_flags & CG_EDGE_FLAG_IDEMPOTENT_COPY) != 0u);
    assert(edge.needs_inv_basis == 0u && edge.needs_fwd_basis == 0u);
    assert(cg_requant_classify(cg_codec_from_name("int4_g128"), cg_codec_from_name("int4_g128"),
                               CG_BASIS_FWHT_128, CG_BASIS_FWHT_128, CG_LAYOUT_DEFAULT, CG_LAYOUT_FLAT_K16B, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_LOSSLESS_REPACK);
    assert((edge.edge_flags & CG_EDGE_FLAG_IDEMPOTENT_COPY) == 0u);
    assert(cg_requant_classify(cg_codec_from_name("tq1_0"), cg_codec_from_name("tq2_0"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_DEFAULT, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_LOSSLESS_REPACK);
    assert(cg_requant_classify(cg_codec_from_name("tq1_0"), cg_codec_from_name("trit5"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_DEFAULT, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_LOSSLESS_REPACK);

    /* 3. ZERO_REPACK_PEEL */
    assert(cg_requant_classify(cg_codec_from_name("prog23_q3"), cg_codec_from_name("prog23_q2"),
                               CG_BASIS_FWHT_128, CG_BASIS_FWHT_128, CG_LAYOUT_DEFAULT, CG_LAYOUT_DEFAULT, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_ZERO_REPACK_PEEL && edge.fast_path_available == 1u);
    assert(cg_requant_classify(cg_codec_from_name("int7_g128_peel"), cg_codec_from_name("int6_g128_peel"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_SPLIT_PLANE_PEEL, CG_LAYOUT_SPLIT_PLANE_PEEL, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_ZERO_REPACK_PEEL);
    assert(cg_requant_classify(cg_codec_from_name("int6_g128_peel"), cg_codec_from_name("int4_g128"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_SPLIT_PLANE_PEEL, CG_LAYOUT_FLAT_K16B, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_ZERO_REPACK_PEEL);

    /* 4. NEAR_LOSSLESS_REPACK */
    assert(cg_requant_classify(cg_codec_from_name("fp16"), cg_codec_from_name("ozaki2_soa"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_DEFAULT, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_NEAR_LOSSLESS_REPACK && edge.fast_path_available == 1u);
    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("ozaki2_soa"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_DEFAULT, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_NEAR_LOSSLESS_REPACK && edge.fast_path_available == 1u);

    /* 5. SAFE_DOWNQUANT: T1->T3 requires Hessian + DOUBLE_QUANT_FP8; dst.bpw < 3.0 requires Hessian; T0->T1 no Hessian */
    assert(cg_requant_classify(cg_codec_from_name("fp8_e4m3_b128"), cg_codec_from_name("int4_g128"),
                               CG_BASIS_NONE, CG_BASIS_FWHT_128, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_FLAT_K16B, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_SAFE_DOWNQUANT);
    assert(edge.needs_hessian == 1u);
    assert((edge.edge_flags & CG_EDGE_FLAG_DOUBLE_QUANT_FP8) != 0u);
    assert(edge.needs_inv_basis == 0u && edge.needs_fwd_basis == 1u);

    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("fq2"),
                               CG_BASIS_NONE, CG_BASIS_FWHT_128, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_DEFAULT, 16, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_SAFE_DOWNQUANT);
    assert(edge.needs_hessian == 1u);
    assert(edge.needs_two_pass_stats == 1u);

    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("int8"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_ROW_MAJOR, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_SAFE_DOWNQUANT);
    assert(edge.needs_hessian == 0u);
    assert((edge.edge_flags & CG_EDGE_FLAG_DOUBLE_QUANT_FP8) == 0u);

    /* 6. LOSSY_TRANSCODE + GROUP_COARSEN_LOSSY + inv/fwd basis */
    assert(cg_requant_classify(cg_codec_from_name("q4_0"), cg_codec_from_name("int4_g128"),
                               CG_BASIS_FWHT_128, CG_BASIS_RHAD_256, CG_LAYOUT_DEFAULT, CG_LAYOUT_FLAT_K16B, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_LOSSY_TRANSCODE);
    assert((edge.edge_flags & CG_EDGE_FLAG_GROUP_COARSEN_LOSSY) != 0u);
    assert(edge.needs_inv_basis == 1u && edge.needs_fwd_basis == 1u);

    assert(cg_requant_classify(cg_codec_from_name("q4_0"), cg_codec_from_name("int4_g128"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_FLAT_K16B, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_LOSSY_TRANSCODE);
    assert((edge.edge_flags & CG_EDGE_FLAG_GROUP_COARSEN_LOSSY) != 0u);

    assert(cg_requant_classify(cg_codec_from_name("int4_g128"), cg_codec_from_name("int4_g128"),
                               CG_BASIS_NONE, CG_BASIS_FWHT_128, CG_LAYOUT_DEFAULT, CG_LAYOUT_DEFAULT, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_LOSSY_TRANSCODE);

    /* 7. REDUNDANT_UPQUANT */
    assert(cg_requant_classify(cg_codec_from_name("q6_k"), cg_codec_from_name("fp8_e4m3_b128"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_ROW_MAJOR, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_REDUNDANT_UPQUANT);

    /* Fail-closed checks */
    edge.abi_version = 42u;
    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("int8"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_DEFAULT, 0, &edge) == CG_ERR_ABI_MISMATCH);
    edge.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_requant_classify(0u, cg_codec_from_name("int8"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_DEFAULT, 0, &edge) == CG_ERR_INVALID_CODEC);
    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("int8"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_DEFAULT, -1, &edge) == CG_ERR_INVALID_ARG);
    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("int8"),
                               99u, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_DEFAULT, 0, &edge) == CG_ERR_INVALID_ARG);

    printf("CLASSIFY_PASSED\n");
    return 0;
}
"""


def _expected_catalog_weight_codecs() -> set[str]:
    from gpu_diag_lib.codegen_codec_registry import canonical_weight_codec_id

    qc = tomllib.loads((SKILL_DIR / "config" / "cuda" / "quant_catalog.toml").read_text(encoding="utf-8"))
    raw: set[str] = set()
    for group in (
        "planar_imma",
        "vdict",
        "modern_gemv",
        "modern_imma",
        "gguf",
        "gemv_base",
        "imma_base",
        "imma_swapab_only",
        "imma_s4",
    ):
        raw.update(qc["quants"][group])
    for tbl in (
        "ext_gemv_specs",
        "exl3_bits",
        "fitq2_specs",
        "gguf_block_elems",
        "scale_word_k_extra",
        "swapab_spec_static",
        "imma_s4_specs",
    ):
        raw.update(qc[tbl])
    canon = {canonical_weight_codec_id(x) for x in raw}
    expanded: set[str] = set()
    for c in canon:
        if c in MULTI_RATE_CATALOG_FAMILIES:
            expanded.update(MULTI_RATE_CATALOG_FAMILIES[c])
        else:
            expanded.add(c)
    expanded.update({"ozaki2_soa", "bf16_tca_tbe", "fp8_e4m3_tca_tbe", "fp32", "fp16", "bf16", "int8_row"})
    return expanded


class AbiSchemaCodecTableTests(unittest.TestCase):
    def _compile_and_run_c(self, main_src: str, *, check_cpp20: bool = False) -> str:
        from gpu_diag_lib.codegen_abi_gen import (
            render_cg_codec_abi_h,
            render_cg_codec_table_c,
            render_cg_requant_abi_h,
            render_cg_requant_table_c,
        )

        codec_h = render_cg_codec_abi_h()
        requant_h = render_cg_requant_abi_h()
        codec_c = render_cg_codec_table_c()
        requant_c = render_cg_requant_table_c()
        for hdr in (codec_h, requant_h):
            self.assertNotIn("CG_TARGET_RUNG_", hdr)
            self.assertNotIn("size_t", hdr)
            self.assertNotIn("typedef enum", hdr)
            self.assertNotIn("bool ", hdr)

        with tempfile.TemporaryDirectory(prefix="cg_abi_cc_") as td:
            d = Path(td)
            (d / "cg_codec_abi.h").write_text(codec_h, encoding="utf-8")
            (d / "cg_requant_abi.h").write_text(requant_h, encoding="utf-8")
            (d / "cg_codec_table.c").write_text(codec_c, encoding="utf-8")
            (d / "cg_requant_table.c").write_text(requant_c, encoding="utf-8")
            (d / "harness.c").write_text(main_src, encoding="utf-8")
            exe = d / "harness"
            res_c = subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wpadded",
                    str(d / "cg_codec_table.c"),
                    str(d / "cg_requant_table.c"),
                    str(d / "harness.c"),
                    "-I",
                    str(d),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_c.returncode, 0, res_c.stderr)
            if check_cpp20:
                (d / "cpp_check.cpp").write_text(
                    '#include "cg_codec_abi.h"\n#include "cg_requant_abi.h"\nint main() { return 0; }\n',
                    encoding="utf-8",
                )
                res_cpp = subprocess.run(
                    [
                        "c++",
                        "-std=c++20",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-Wpadded",
                        "-c",
                        str(d / "cpp_check.cpp"),
                        "-I",
                        str(d),
                        "-o",
                        str(d / "cpp_check.o"),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res_cpp.returncode, 0, res_cpp.stderr)
            res_run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(res_run.returncode, 0, res_run.stderr + res_run.stdout)
            return res_run.stdout

    def test_abi_schema_defines_constants_and_fourteen_zero_pad_structs(self) -> None:
        from gpu_diag_lib.config_loader import REQUIRED_CONFIG_FILES, load_abi_schema_cfg

        self.assertIn("abi_schema.toml", REQUIRED_CONFIG_FILES)
        schema = load_abi_schema_cfg()
        self.assertEqual(int(schema["abi_version"]), 1)
        consts = schema["constants"]
        for sec in (
            "dtype",
            "basis",
            "layout",
            "scale_fmt",
            "edge",
            "edge_flag",
            "requant_flag",
            "holdout_flag",
            "hessian_flag",
            "plan_flag",
            "err",
        ):
            self.assertIn(sec, consts)
        self.assertEqual(int(consts["layout"]["TCA_TBE"]), 8)
        self.assertEqual(int(consts["edge"]["ENTROPY_LOSSLESS"]), 7)
        self.assertEqual(int(consts["requant_flag"]["ROUTED_EXPERT"]), 1 << 12)
        self.assertEqual(int(consts["requant_flag"]["OLS_ROW_SCALE"]), 1 << 13)
        self.assertEqual(int(consts["hessian_flag"]["HAS_DXXT"]), 1 << 5)
        self.assertEqual(int(consts["hessian_flag"]["HAS_HOUT"]), 1 << 6)
        self.assertEqual(int(consts["hessian_flag"]["FP64_CHOL"]), 1 << 7)
        self.assertEqual(int(consts["plan_flag"]["ENFORCE_TOPS_FLOOR"]), 1 << 3)
        self.assertEqual(int(consts["err"]["CUDA_ERROR"]), -15)
        structs = schema["structs"]
        self.assertEqual(set(structs.keys()), set(EXPECTED_STRUCT_SIZES.keys()))
        for name, exp_size in EXPECTED_STRUCT_SIZES.items():
            self.assertEqual(int(structs[name]["size_bytes"]), exp_size, name)
            fields = structs[name]["fields"]
            self.assertEqual(fields[0]["name"], "struct_size")
            self.assertEqual(fields[1]["name"], "abi_version")
            self.assertEqual(fields[0]["type"], "uint32_t")
            self.assertEqual(fields[1]["type"], "uint32_t")

    def test_weight_codecs_cover_catalog_and_unique_ids(self) -> None:
        from gpu_diag_lib.config_loader import load_codecs_cfg

        cd = load_codecs_cfg()
        wc = cd["weight_codecs"]
        seen_ids: dict[int, str] = {}
        for name, entry in wc.items():
            cid = int(entry["codec_id"])
            self.assertGreaterEqual(cid, 1, name)
            self.assertLessEqual(cid, 255, name)
            self.assertNotIn(cid, seen_ids, f"duplicate codec_id {cid}: {name} vs {seen_ids.get(cid)}")
            seen_ids[cid] = name
            self.assertIn(entry["tier"], ("T0", "T1", "T2", "T3", "T4", "T5", "T6"), name)
            self.assertIsInstance(entry["is_asymmetric"], bool, name)
        expected = _expected_catalog_weight_codecs()
        missing = sorted(expected - set(wc.keys()))
        self.assertEqual(missing, [], f"missing codecs: {missing}")
        self.assertEqual(int(wc["bf16_tca_tbe"]["codec_id"]), 23)
        self.assertEqual(int(wc["fp8_e4m3_tca_tbe"]["codec_id"]), 24)
        self.assertEqual(int(wc["int6_g128_peel"]["codec_id"]), 210)
        self.assertEqual(int(wc["w8_fp4_ksplit_7p5b"]["codec_id"]), 216)
        rr = cd["requant_rules"]
        for cls in EXPECTED_REQUANT_CLASSES:
            self.assertIn(cls, rr["classes"])

    def test_duplicate_codec_id_fails_config_validation(self) -> None:
        from gpu_diag_lib.config_loader import validate_skill_configs

        with tempfile.TemporaryDirectory(prefix="cg_dup_cid_") as td:
            fake = Path(td) / "skill"
            shutil.copytree(SKILL_DIR / "config", fake / "config")
            codecs_p = fake / "config" / "codecs.toml"
            txt = codecs_p.read_text(encoding="utf-8")
            mutated = txt.replace("codec_id = 2\n", "codec_id = 1\n", 1)
            self.assertNotEqual(txt, mutated)
            codecs_p.write_text(mutated, encoding="utf-8")
            errs = validate_skill_configs(fake)
            self.assertTrue(any("duplicate" in e.lower() and "codec_id" in e.lower() for e in errs), errs)

    def test_missing_catalog_weight_codec_fails_config_validation(self) -> None:
        from gpu_diag_lib.config_loader import validate_skill_configs

        with tempfile.TemporaryDirectory(prefix="cg_miss_wc_") as td:
            fake = Path(td) / "skill"
            shutil.copytree(SKILL_DIR / "config", fake / "config")
            codecs_p = fake / "config" / "codecs.toml"
            lines = codecs_p.read_text(encoding="utf-8").splitlines()
            out_lines: list[str] = []
            skip = False
            for ln in lines:
                if ln.strip() == "[weight_codecs.q4_0]":
                    skip = True
                    continue
                if skip and ln.strip().startswith("["):
                    skip = False
                if not skip:
                    out_lines.append(ln)
            codecs_p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            errs = validate_skill_configs(fake)
            self.assertTrue(any("q4_0" in e for e in errs), errs)

    def test_kv_ladder_has_ear_and_cvar_bounds(self) -> None:
        from gpu_diag_lib.config_loader import load_codecs_cfg

        cd = load_codecs_cfg()
        for cid in cd["kv_codec_order"]:
            inv = cd["kv_codecs"][cid]["accuracy_invariants"]
            self.assertIn("ear_floor", inv, cid)
            self.assertIn("cvar10_tv_max", inv, cid)
            ear = float(inv["ear_floor"])
            cvar = float(inv["cvar10_tv_max"])
            self.assertGreaterEqual(ear, 0.0, cid)
            self.assertLessEqual(ear, 1.0, cid)
            self.assertGreaterEqual(cvar, 0.0, cid)
            self.assertLessEqual(cvar, 1.0, cid)
        self.assertGreaterEqual(float(cd["kv_codecs"]["k5v5"]["accuracy_invariants"]["ear_floor"]), 0.99)
        self.assertGreater(
            float(cd["kv_codecs"]["q8"]["accuracy_invariants"]["ear_floor"]),
            float(cd["kv_codecs"]["k4v4"]["accuracy_invariants"]["ear_floor"]),
        )

    def test_fitq_t_unit_hex_matches_syav_scale(self) -> None:
        qc = tomllib.loads((SKILL_DIR / "config" / "cuda" / "quant_catalog.toml").read_text(encoding="utf-8"))
        for name in ("fitq_t2", "fitq_t2p5", "fitq_t3"):
            unit_hex = int(qc["fitq2_specs"][name][10])
            self.assertEqual(unit_hex, 0x3C938F04, name)
            unit_val = struct.unpack("<f", struct.pack("<I", unit_hex))[0]
            self.assertLess(abs(unit_val - (1.0 / 55.5169)), 1e-5, name)

    def test_codec_lookup_and_weight_layout_bytes_guards(self) -> None:
        out = self._compile_and_run_c(C_LAYOUT_AND_LOOKUP_MAIN, check_cpp20=True)
        self.assertIn("LAYOUT_AND_LOOKUP_PASSED", out)

    def test_requant_classify_seven_classes_and_flags(self) -> None:
        out = self._compile_and_run_c(C_CLASSIFY_MAIN, check_cpp20=False)
        self.assertIn("CLASSIFY_PASSED", out)

    def test_misaligned_struct_fails_wpadded_gate(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_abi_h

        hdr = render_cg_codec_abi_h()
        bad_hdr = hdr.replace("uint32_t _pad0;\n    uint64_t data_ptr;", "uint64_t data_ptr;", 1)
        self.assertNotEqual(hdr, bad_hdr)
        with tempfile.TemporaryDirectory(prefix="cg_abi_pad_") as td:
            d = Path(td)
            (d / "cg_codec_abi.h").write_text(bad_hdr, encoding="utf-8")
            (d / "check.c").write_text('#include "cg_codec_abi.h"\nint ok = 1;\n', encoding="utf-8")
            (d / "check.cpp").write_text('#include "cg_codec_abi.h"\nint ok = 1;\n', encoding="utf-8")
            for cmd in (
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wpadded", "-c", str(d / "check.c"), "-I", str(d), "-o", str(d / "check.o")],
                ["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wpadded", "-c", str(d / "check.cpp"), "-I", str(d), "-o", str(d / "check_cpp.o")],
            ):
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertNotEqual(res.returncode, 0, f"expected -Wpadded -Werror failure for {cmd[0]}")

    def test_abi_gen_uses_runtime_templates(self) -> None:
        src = (SKILL_DIR / "scripts" / "gpu_diag_lib" / "codegen_abi_gen.py").read_text(encoding="utf-8")
        for tmpl_name in (
            "cg_codec_abi.h.tmpl",
            "cg_requant_abi.h.tmpl",
            "cg_codec_table.c.tmpl",
            "cg_requant_table.c.tmpl",
        ):
            self.assertIn(tmpl_name, src)
            self.assertTrue((SKILL_DIR / "templates" / "common" / "runtime" / tmpl_name).is_file())

    def test_classify_group_coarsen_only_for_quantized_tiers(self) -> None:
        src = r"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "cg_requant_abi.h"
int main(void) {
    CgRequantEdgeInfo edge;
    memset(&edge, 0, sizeof(edge));
    edge.struct_size = (uint32_t)sizeof(edge);
    edge.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("int4_g128"),
                               CG_BASIS_NONE, CG_BASIS_FWHT_128, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_FLAT_K16B, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_SAFE_DOWNQUANT);
    assert((edge.edge_flags & CG_EDGE_FLAG_GROUP_COARSEN_LOSSY) == 0u);
    assert((edge.edge_flags & CG_EDGE_FLAG_ASYM_PREFERRED) != 0u);

    assert(cg_requant_classify(cg_codec_from_name("q4_0"), cg_codec_from_name("int4_g128"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_FLAT_K16B, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_LOSSY_TRANSCODE);
    assert((edge.edge_flags & CG_EDGE_FLAG_GROUP_COARSEN_LOSSY) != 0u);

    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("int8"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_ROW_MAJOR, 0, &edge) == CG_ERR_OK);
    assert((edge.edge_flags & CG_EDGE_FLAG_ASYM_PREFERRED) == 0u);
    printf("COARSEN_CHECK_PASSED\n");
    return 0;
}
"""
        self.assertIn("COARSEN_CHECK_PASSED", self._compile_and_run_c(src))

    def test_classify_tier_first_upquant_and_compressed_downquant(self) -> None:
        src = r"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "cg_requant_abi.h"
int main(void) {
    CgRequantEdgeInfo edge;
    memset(&edge, 0, sizeof(edge));
    edge.struct_size = (uint32_t)sizeof(edge);
    edge.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_requant_classify(cg_codec_from_name("fp8_e4m3_tca_tbe"), cg_codec_from_name("int7_g128_peel"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_TCA_TBE, CG_LAYOUT_SPLIT_PLANE_PEEL, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_SAFE_DOWNQUANT);
    assert(edge.needs_hessian == 0u);
    assert((edge.edge_flags & CG_EDGE_FLAG_DOUBLE_QUANT_FP8) == 0u);

    assert(cg_requant_classify(cg_codec_from_name("iq1_s"), cg_codec_from_name("fq1p5"),
                               CG_BASIS_NONE, CG_BASIS_FWHT_128, CG_LAYOUT_DEFAULT, CG_LAYOUT_TILE_16X16, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_REDUNDANT_UPQUANT);

    assert(cg_requant_classify(cg_codec_from_name("q6_k"), cg_codec_from_name("fp8_e4m3_b128"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_DEFAULT, CG_LAYOUT_ROW_MAJOR, 0, &edge) == CG_ERR_OK);
    assert(edge.edge_kind == CG_EDGE_REDUNDANT_UPQUANT);
    printf("TIER_ORDER_PASSED\n");
    return 0;
}
"""
        self.assertIn("TIER_ORDER_PASSED", self._compile_and_run_c(src))

    def test_classify_svd_rank_and_basis_change_disable_fast_path(self) -> None:
        src = r"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "cg_requant_abi.h"
int main(void) {
    CgRequantEdgeInfo edge;
    memset(&edge, 0, sizeof(edge));
    edge.struct_size = (uint32_t)sizeof(edge);
    edge.abi_version = CG_CODEC_ABI_VERSION;

    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("bf16_tca_tbe"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_TCA_TBE, 16, &edge) == CG_ERR_OK);
    assert(edge.edge_kind != CG_EDGE_ENTROPY_LOSSLESS);
    assert(edge.fast_path_available == 0u);
    assert(edge.needs_two_pass_stats == 1u);

    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("bf16"),
                               CG_BASIS_NONE, CG_BASIS_NONE, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_ROW_MAJOR, 16, &edge) == CG_ERR_OK);
    assert(edge.fast_path_available == 0u);
    assert(edge.needs_two_pass_stats == 1u);

    assert(cg_requant_classify(cg_codec_from_name("bf16"), cg_codec_from_name("bf16"),
                               CG_BASIS_NONE, CG_BASIS_FWHT_128, CG_LAYOUT_ROW_MAJOR, CG_LAYOUT_ROW_MAJOR, 0, &edge) == CG_ERR_OK);
    assert(edge.fast_path_available == 0u);
    assert(edge.needs_fwd_basis == 1u);

    assert(cg_requant_classify(cg_codec_from_name("prog23_q3"), cg_codec_from_name("prog23_q2"),
                               CG_BASIS_FWHT_128, CG_BASIS_FWHT_128, CG_LAYOUT_DEFAULT, CG_LAYOUT_DEFAULT, 16, &edge) == CG_ERR_OK);
    assert(edge.fast_path_available == 0u);
    assert(edge.needs_two_pass_stats == 1u);
    printf("SVD_FAST_PATH_PASSED\n");
    return 0;
}
"""
        self.assertIn("SVD_FAST_PATH_PASSED", self._compile_and_run_c(src))

    def test_weight_layout_bytes_two_dim_tile_shape(self) -> None:
        src = r"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "cg_codec_abi.h"
int main(void) {
    CgWeightDesc wdesc;
    CgWeightLayoutBytes lbytes;
    memset(&wdesc, 0, sizeof(wdesc));
    memset(&lbytes, 0, sizeof(lbytes));
    wdesc.struct_size = (uint32_t)sizeof(wdesc);
    wdesc.abi_version = CG_CODEC_ABI_VERSION;
    wdesc.codec_id = cg_codec_from_name("fq2");
    wdesc.layout_id = CG_LAYOUT_TILE_16X16;
    wdesc.basis_id = CG_BASIS_FWHT_128;
    wdesc.scale_fmt = CG_SCALE_FMT_NONE;
    wdesc.n_rows = 16;
    wdesc.k_cols = 128;
    lbytes.struct_size = (uint32_t)sizeof(lbytes);
    lbytes.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_OK);
    assert(lbytes.data_bytes == 512u);

    wdesc.k_cols = 120;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    printf("TILE_2D_LAYOUT_PASSED\n");
    return 0;
}
"""
        self.assertIn("TILE_2D_LAYOUT_PASSED", self._compile_and_run_c(src))

    def test_weight_layout_bytes_rejects_invalid_enum_and_flatquant_dims(self) -> None:
        src = r"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "cg_codec_abi.h"
int main(void) {
    CgWeightDesc wdesc;
    CgWeightLayoutBytes lbytes;
    memset(&wdesc, 0, sizeof(wdesc));
    memset(&lbytes, 0, sizeof(lbytes));
    wdesc.struct_size = (uint32_t)sizeof(wdesc);
    wdesc.abi_version = CG_CODEC_ABI_VERSION;
    wdesc.codec_id = cg_codec_from_name("int4_g128");
    wdesc.layout_id = CG_LAYOUT_FLAT_K16B;
    wdesc.basis_id = CG_BASIS_FWHT_128;
    wdesc.scale_fmt = CG_SCALE_FMT_UE8M7;
    wdesc.n_rows = 128;
    wdesc.k_cols = 128;
    lbytes.struct_size = (uint32_t)sizeof(lbytes);
    lbytes.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_OK);

    wdesc.layout_id = 99u;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    wdesc.layout_id = CG_LAYOUT_TCA_TBE;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    wdesc.layout_id = CG_LAYOUT_FLAT_K16B;

    wdesc.basis_id = 99u;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    wdesc.basis_id = CG_BASIS_FLATQUANT_KRON;
    wdesc.p_l_dim = 0;
    wdesc.p_r_dim = 64;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    wdesc.p_l_dim = 64;
    wdesc.p_r_dim = 0;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    wdesc.p_r_dim = 64;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_OK);
    assert(lbytes.basis_bytes == (uint64_t)(64 * 64 + 64 * 64) * 4u);

    wdesc.scale_fmt = 99u;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    wdesc.scale_fmt = CG_SCALE_FMT_UE8M7;

    wdesc.cb_entries = -1;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    wdesc.cb_entries = 0;
    wdesc.cb_vec_dim = -1;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_INVALID_ARG);
    printf("ENUM_GUARD_PASSED\n");
    return 0;
}
"""
        self.assertIn("ENUM_GUARD_PASSED", self._compile_and_run_c(src))

    def test_weight_layout_bytes_defaults_group_size_from_block_elems(self) -> None:
        src = r"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "cg_codec_abi.h"
int main(void) {
    CgWeightDesc wdesc;
    CgWeightLayoutBytes lbytes;
    memset(&wdesc, 0, sizeof(wdesc));
    memset(&lbytes, 0, sizeof(lbytes));
    wdesc.struct_size = (uint32_t)sizeof(wdesc);
    wdesc.abi_version = CG_CODEC_ABI_VERSION;
    wdesc.codec_id = cg_codec_from_name("int4_g128");
    wdesc.layout_id = CG_LAYOUT_DEFAULT;
    wdesc.basis_id = CG_BASIS_NONE;
    wdesc.scale_fmt = CG_SCALE_FMT_UE8M7;
    wdesc.n_rows = 4096;
    wdesc.k_cols = 4096;
    wdesc.group_size = 0;
    lbytes.struct_size = (uint32_t)sizeof(lbytes);
    lbytes.abi_version = CG_CODEC_ABI_VERSION;
    assert(cg_weight_layout_bytes(&wdesc, &lbytes) == CG_ERR_OK);
    assert(lbytes.scales_bytes == (uint64_t)4096 * (uint64_t)(4096 / 128) * 2u);
    printf("DEFAULT_GROUP_SIZE_PASSED\n");
    return 0;
}
"""
        self.assertIn("DEFAULT_GROUP_SIZE_PASSED", self._compile_and_run_c(src))


if __name__ == "__main__":
    unittest.main()
