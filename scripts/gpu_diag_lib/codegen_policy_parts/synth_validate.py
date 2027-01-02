"""Input validation and hardware-capability normalization for `synthesize_policies`."""
from __future__ import annotations

from typing import Any

from ..codegen_codec_registry import resolve_quant_alias, validate_kv_producer_math
from ..codegen_wave import (
    PART_DTYPES,
    parse_split_mode,
    resolve_device_geometry,
    resolve_device_vram_gb,
    resolve_rung_and_sm,
)
from ..cuda_caps import get_sm_feature_flags, resolve_sm_hw_caps_authoritative
from ..ptxas_tool import _SM_HW_CAPS
from .constants import (
    _SWAPAB_SPEC,
    ATTN_MLA_SWA_MODES,
    ATTN_PREFILL_BIDIR_MODES,
    ATTN_PREFILL_MODES,
    ATTN_QUANTS,
    ATTN_VERIFY_MODES,
    ATTN_VERIFY_PARITY_MAP,
    BLOCK_LDLQ_MODES,
    COLLECTIVE_MODES,
    DEQUANT_TILE_MODES,
    EMBED_MODES,
    EXL3_FITQ2_VDICT_QUANTS,
    EXT_GEMV_QUANTS,
    EXT_GEMV_SPECS,
    FAST_EXPS,
    GDN_SSM_MODES,
    GEMV_QUANTS,
    GGUF_BLOCK_ELEMS,
    GGUF_QUANTS,
    IMMA_OUT_EPILOGUES,
    IMMA_QUANTS,
    IMMA_S4_OUT_EPILOGUES,
    IMMA_S4_QUANTS,
    IMMA_SWAPAB_ONLY_QUANTS,
    IO_DTYPES,
    KV_PACKS,
    LM_HEAD_QUANTS,
    MODERN_IMMA_QUANTS,
    MOE_EPILOGUES,
    MOE_GEMM_MODES,
    NORM_EPILOGUES,
    PARETO_R9_QUANTS,
    PLANAR_IMMA_QUANTS,
    REPACK_MODES,
    RUNG_ISA_MODES,
    SAMPLE_MODES,
    SCALE_FMTS,
    SPEC_CTRL_MODES,
    SUBLAYER_L2_MODES,
    SUPPORTED_OPS,
    TRAIN_BWD_MODES,
    TRAIN_OPT_MODES,
    TRELLIS_DP_EPILOGUES,
    VISION_MODES,
    compute_paged_4k_geometry,
)
from .helpers import parse_sm_arch


def validate_policy_request(
    *,
    op: str,
    sm: str | None,
    rung: str | None,
    sm_count: int | None,
    l2_mb: float | None,
    vram_gb: float | None,
    batch_size: int,
    n_q_heads: int,
    n_kv_heads: int,
    split_kv: str | int | None,
    split_size: int | None,
    split_k: str | int | None,
    batch_invariant: bool,
    d_m_ptr: bool,
    quant: str | None,
    epilogue: str | None,
    out_epilogue: str | None,
    io_dtype: str | None,
    part_dtype: str | None = None,
    kv_pack: str | None,
    page_tokens: int | None,
    scale_fmt: str | None,
    fast_exp: str | None,
    group_m: int | None,
    states: int | None,
    steps: int | None,
    m_dim: int | None,
    n_dim: int | None,
    k_dim: int | None,
    head_dim: int | None,
    top_k: int | None,
    max_regs: int | None,
    threads: int | None,
    max_smem_kb: float | None,
    min_ctas: int | None,
    experimental_capmerc_e0m3: bool,
) -> dict[str, Any]:
    op_norm = (op or "").strip().lower()
    hd: int | None = None
    tk: int | None = None
    st_n: int | None = None
    steps_n: int | None = None
    if op_norm not in SUPPORTED_OPS:
        raise ValueError(f"Unsupported `--op` `{op}` (supported: {', '.join(SUPPORTED_OPS)}).")

    _req_rung, resolved_sm = resolve_rung_and_sm(rung, sm)
    sm_norm, sm_num = parse_sm_arch(resolved_sm)
    if sm_num < 61:
        raise ValueError(
            f"Unsupported CUDA target `{sm_norm}`: minimum supported architecture is `sm_61` (`r0_dp4a`, hardware `dp4a`); "
            "pre-sm_61 targets (`sm_35..sm_60`) lack hardware `IDP.4A` (`dp4a`) and are not supported."
        )
    caps_tuple, caps_source = resolve_sm_hw_caps_authoritative(sm_norm, fallback_table=_SM_HW_CAPS)
    (
        max_regs_per_sm,
        max_warps_per_sm,
        max_ctas_per_sm,
        max_smem_per_sm,
        reserved_smem_bytes,
        smem_align_bytes,
        max_barriers_per_sm,
        max_smem_per_block,
    ) = caps_tuple
    hw_features = get_sm_feature_flags(sm_norm)
    eff_sm_count, eff_l2_mb, geom_source = resolve_device_geometry(sm_num, sm_count, l2_mb)
    eff_vram_gb = resolve_device_vram_gb(sm_num, vram_gb)

    split_kv_mode = parse_split_mode(str(split_kv) if split_kv is not None else None, "--split-kv", 64)
    split_k_mode = parse_split_mode(str(split_k) if split_k is not None else None, "--split-k", 10, allow_streamk=True)
    if (split_kv_mode != "off" or split_size is not None) and op_norm not in ("attn_decode", "attn_verify"):
        raise ValueError(f"`--split-kv` / `--split-size` are supported on `--op attn_decode` / `attn_verify` only (got `{op_norm}`).")
    if (split_k_mode != "off" or d_m_ptr) and op_norm not in ("imma", "imma_s4", "train_bwd"):
        raise ValueError(f"`--split-k` / `--d-m-ptr` are supported on `--op imma` / `imma_s4` / `train_bwd` only (got `{op_norm}`).")
    if split_k_mode == "streamk":
        if op_norm != "imma":
            raise ValueError(f"`--split-k streamk` is supported on `--op imma` SwapAB only (got `{op_norm}`).")
        if d_m_ptr or batch_invariant:
            raise ValueError("`--split-k streamk` does not support `--d-m-ptr` or `--batch-invariant` yet (use fixed shape or `--split-k <S>`).")
    if batch_invariant and op_norm not in ("attn_decode", "attn_verify", "imma", "imma_s4", "train_bwd"):
        raise ValueError(f"`--batch-invariant` is supported on `attn_decode`, `attn_verify`, `imma`, `imma_s4`, or `train_bwd` only (got `{op_norm}`).")
    if batch_size < 1:
        raise ValueError(f"`--batch-size` must be >= 1 (got {batch_size}).")
    if n_q_heads < 1 or n_kv_heads < 1 or n_q_heads % n_kv_heads != 0:
        raise ValueError(f"Invalid GQA head geometry (`n_q_heads={n_q_heads}`, `n_kv_heads={n_kv_heads}`).")

    if max_regs is not None and (max_regs < 16 or max_regs > 255):
        raise ValueError(f"`--max-regs` must be in [16, 255] (got {max_regs}).")
    if threads is not None and (threads < 32 or threads > 1024 or threads % 32 != 0):
        raise ValueError(f"`--threads` must be a multiple of 32 in [32, 1024] (got {threads}).")
    if min_ctas is not None and (min_ctas < 1 or min_ctas > max_ctas_per_sm):
        raise ValueError(f"`--min-ctas` must be in [1, {max_ctas_per_sm}] for {sm_norm} (got {min_ctas}).")

    smem_cap_bytes = max_smem_per_block
    if max_smem_kb is not None:
        if max_smem_kb <= 0:
            raise ValueError(f"`--max-smem-kb` must be > 0 (got {max_smem_kb}).")
        req_bytes = int(max_smem_kb * 1024.0)
        if req_bytes > max_smem_per_block:
            raise ValueError(
                f"`--max-smem-kb {max_smem_kb}` ({req_bytes} B) exceeds {sm_norm} per-block SMEM cap ({max_smem_per_block} B)."
            )
        smem_cap_bytes = req_bytes

    warnings: list[str] = []
    q_norm: str | None = None
    e_norm: str | None = None
    oe_norm: str | None = None
    io_norm: str = (io_dtype or "fp32").strip().lower()
    if io_norm not in IO_DTYPES:
        raise ValueError(f"Unsupported `--io-dtype` `{io_dtype}` (supported: {', '.join(IO_DTYPES)}).")
    part_norm: str = (part_dtype or "fp32").strip().lower()
    if part_norm not in PART_DTYPES:
        raise ValueError(f"Unsupported `--part-dtype` `{part_dtype}` (supported: {', '.join(PART_DTYPES)}).")
    if part_norm != "fp32":
        if op_norm == "attn_verify":
            q_chk = (quant or "k5v5_verify").strip().lower()
            if q_chk not in ATTN_VERIFY_PARITY_MAP:
                raise ValueError(f"`--part-dtype {part_norm}` on `attn_verify` requires a parity/IMMA verify mode (got `{q_chk}`).")
            if part_norm not in ("i16_ue8m7", "q15_16"):
                raise ValueError(f"`--part-dtype {part_norm}` is unsupported on `attn_verify` (expected `fp32`, `i16_ue8m7`, or `q15_16`).")
        else:
            if part_norm == "q15_16":
                raise ValueError("`--part-dtype q15_16` is supported on `--op attn_verify` parity/IMMA modes only.")
            if op_norm != "imma" or sm_num < 80:
                raise ValueError(f"`--part-dtype {part_norm}` requires `--op imma` on `sm_80+` SwapAB (got `{op_norm}` on `{sm_norm}`).")
            if split_k_mode == "off" or split_k_mode == "streamk" or split_k_mode == 1 or batch_invariant:
                raise ValueError(
                    f"`--part-dtype {part_norm}` requires active 2-step `--split-k` (`auto` or `2..10`, without `--batch-invariant`; got `{split_k_mode}`)."
                )
            if n_dim is not None and (n_dim <= 0 or n_dim % 128 != 0):
                raise ValueError(f"`--part-dtype {part_norm}` requires `-N` to be a multiple of 128 (got {n_dim}).")
    pack_norm: str | None = None
    scale_norm: str | None = None
    exp_norm: str | None = None
    ptok_norm: int | None = None
    page_geo: dict[str, Any] | None = None

    if group_m is not None and (group_m < 1 or group_m > 32):
        raise ValueError(f"`--group-m` must be in [1, 32] (got {group_m}).")

    if op_norm == "gemv":
        q_res, _ = resolve_quant_alias("gemv", quant, sm_num=sm_num)
        q_norm = (q_res or "q8_0p").strip().lower()
        if io_norm != "fp32" and not (
            io_norm == "i8_ue8m7" and (q_norm in EXL3_FITQ2_VDICT_QUANTS or q_norm in PARETO_R9_QUANTS or q_norm in ("int4_g128", "nvfp4", "q4_0", "q8_0p", "int8_row"))
        ):
            raise ValueError(
                f"`gemv/{q_norm}` supports `--io-dtype fp32` only (got `{io_norm}`; "
                "`i8_ue8m7` supported on exl3/fitq2/vdict/pareto_r9/int4_g128/nvfp4/q4_0/q8_0p/int8_row)."
            )
        if q_norm in PARETO_R9_QUANTS:
            io_norm = "i8_ue8m7"
            if sm_num < 80:
                raise ValueError(f"`gemv/{q_norm}` requires `sm_80+` (got `{sm_norm}`).")
        if io_norm == "i8_ue8m7" and n_dim is not None and (n_dim <= 0 or n_dim % 128 != 0):
            raise ValueError(
                f"`gemv/{q_norm} --io-dtype i8_ue8m7` requires `-N` to be a positive multiple of 128 (got {n_dim})."
            )
        if q_norm not in GEMV_QUANTS:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `gemv` (supported: {', '.join(GEMV_QUANTS)}).")
        if q_norm in EXT_GEMV_QUANTS:
            k_req = EXT_GEMV_SPECS[q_norm][0]
        elif q_norm in GGUF_QUANTS:
            k_req = GGUF_BLOCK_ELEMS[q_norm]
        elif q_norm == "plain8_g512":
            k_req = 512
        elif q_norm in ("mxfp8", "fp8_e4m3_b128", "fp8_e5m2_b128", "int4_g128", "trellis_2b", "trellis_4b", "trellis_8b_pair"):
            k_req = 128
        elif q_norm in PARETO_R9_QUANTS:
            if q_norm in ("iq1_kt", "iq2_kt", "iq3_kt", "iq4_kt", "iq3_nt", "iq4_nt", "formau1"):
                k_req = 256
            elif q_norm == "leech24_g24_2b":
                k_req = 24
            elif q_norm in ("int6_g128_peel", "int7_g128_peel", "w8_w4_ksplit_6p125b", "w8_w4_ksplit_7p125b", "w8_w4_ksplit_7p625b", "aqlm_2cb_1p5b", "aqlm_2cb_2b", "vptq_res_1p5b", "vptq_res_2b"):
                k_req = 128
            else:
                k_req = 32
        elif q_norm in ("nvfp4", "int8_g64"):
            k_req = 64
        else:
            k_req = 32
        if k_dim is not None and (k_dim <= 0 or k_dim % k_req != 0):
            raise ValueError(f"`gemv` ({q_norm}) requires `-K` to be a positive multiple of {k_req} (got {k_dim}).")
        if sm_num >= 120:
            warnings.append(
                f"{sm_norm} throttles `IDP.4A` (`dp4a`) by 0.5x (4.0 cyc vs 2.0 cyc on sm_89); "
                "for compute-heavy M<=4 projections consider `--op imma`."
            )
    elif op_norm == "repack":
        if io_norm != "fp32":
            raise ValueError(f"`repack` supports `--io-dtype fp32` only (got `{io_norm}`).")
        q_norm = (quant or "flat_k16b").strip().lower()
        if q_norm not in REPACK_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `repack` (supported: {', '.join(REPACK_MODES)}).")
        if q_norm == "q4_0_r8":
            k_req = 32
        elif q_norm in ("q2_x8_block", "planar_u4_p1", "planar_u4_p2", "planar_u4_p3", "planar_u4_p4"):
            k_req = 64
        elif q_norm in ("planar_scales_u8", "planar_scales_u16"):
            k_req = 1
        else:
            k_req = 16 if q_norm in ("flat_k16b", "tile_page4k") else (4 if q_norm == "ozaki2_soa" else (32 if q_norm == "q8_inplace_xpose" else 128))
        if k_dim is not None and (k_dim <= 0 or k_dim % k_req != 0):
            raise ValueError(f"`repack` ({q_norm}) requires `-K` to be a positive multiple of {k_req} (got {k_dim}).")
        if q_norm == "q8_inplace_xpose" and n_dim is not None and (n_dim <= 0 or n_dim % 32 != 0):
            raise ValueError(f"`repack` (q8_inplace_xpose) requires `-N` to be a positive multiple of 32 (got {n_dim}).")
        if q_norm in ("q4_0_r8", "q2_x8_block") and n_dim is not None and (n_dim <= 0 or n_dim % 8 != 0):
            raise ValueError(f"`repack` ({q_norm}) requires `-N` to be a positive multiple of 8 (got {n_dim}).")
    elif op_norm == "rung_isa":
        default_mode = {
            61: "dp4a_4row",
            70: "hmma_884",
            75: "imma_8816_s8",
            80: "transposed_imma_s8",
            86: "transposed_imma_s8",
            89: "transposed_imma_s8",
            90: "wgmma_fp8_ws",
            100: "tcgen05_utcomma_fp4",
            103: "tcgen05_utcomma_fp4",
            120: "omma_sf_nvfp4",
            121: "omma_sf_nvfp4",
        }.get(sm_num, "dp4a_4row")
        q_norm = (quant or default_mode).strip().lower()
        if io_norm != "fp32" and not (q_norm in ("omma_sf_nvfp4", "omma_sf_mxfp4", "tcgen05_utcomma_fp4") and io_norm == "i8_ue8m7"):
            raise ValueError(f"`rung_isa/{q_norm}` supports `--io-dtype fp32` only (got `{io_norm}`).")
        if q_norm in ("omma_sf_nvfp4", "omma_sf_mxfp4", "tcgen05_utcomma_fp4") and io_norm == "i8_ue8m7" and n_dim is not None and (n_dim <= 0 or n_dim % 128 != 0):
            raise ValueError(f"`rung_isa/{q_norm} --io-dtype i8_ue8m7` requires `-N` to be a positive multiple of 128 (got {n_dim}).")
        if q_norm not in RUNG_ISA_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `rung_isa` (supported: {', '.join(RUNG_ISA_MODES)}).")
        if q_norm == "hmma_884" and sm_num != 70:
            raise ValueError(f"`rung_isa/hmma_884` is strictly Volta `sm_70` (got `{sm_norm}`).")
        if q_norm == "imma_8816_s8" and not (75 <= sm_num <= 89):
            raise ValueError(f"`rung_isa/imma_8816_s8` requires `sm_75..sm_89` (got `{sm_norm}`).")
        if q_norm in ("imma_8832_s4", "bmma_88128_xor") and sm_num != 75:
            raise ValueError(f"`rung_isa/{q_norm}` is strictly Turing `sm_75` (got `{sm_norm}`; removed on sm_90a+).")
        if q_norm == "bmma_168256_and" and not (80 <= sm_num <= 90):
            raise ValueError(f"`rung_isa/bmma_168256_and` requires `sm_80..sm_90a` (got `{sm_norm}`; absent on sm_75 and sm_100a+).")
        if q_norm in ("wgmma_fp8_ws", "wgmma_s8_tma") and sm_norm != "sm_90a":
            raise ValueError(f"`rung_isa/{q_norm}` requires exact `sm_90a` target (got `{sm_norm}`).")
        if q_norm in ("tcgen05_utcimma", "tcgen05_utcomma_fp4", "tcgen05_s8_tma") and sm_norm not in ("sm_100a", "sm_103a"):
            raise ValueError(f"`rung_isa/{q_norm}` requires datacenter Blackwell `sm_100a`/`sm_103a` (got `{sm_norm}`; unsupported on sm_120a/sm_107a).")
        if q_norm in ("omma_sf_nvfp4", "omma_sf_mxfp4") and sm_norm not in ("sm_120a", "sm_121a"):
            raise ValueError(f"`rung_isa/{q_norm}` requires consumer Blackwell `sm_120a`/`sm_121a` (got `{sm_norm}`).")
        if q_norm == "transposed_imma_s8" and sm_num < 80:
            raise ValueError(f"`rung_isa/transposed_imma_s8` requires `sm_80+` (got `{sm_norm}`).")
        if experimental_capmerc_e0m3:
            if q_norm != "omma_sf_nvfp4" or sm_norm not in ("sm_120a", "sm_121a"):
                raise ValueError(
                    "`--experimental-capmerc-e0m3` is legal ONLY on `rung_isa/omma_sf_nvfp4` (`scale_vec::4X`) "
                    f"for `sm_120a`/`sm_121a` (got `{q_norm}` @ `{sm_norm}`; `scale_vec::2X` faults and `sm_107` is excluded)."
                )
            warnings.append(
                "EXPERIMENTAL_CAPMERC_E0M3: dual-patch both .nv.capmerc.<text> (sh_type=0x70000016, variant 0x14) and .text in lockstep; "
                "run 1-warp startup self-test for {0, +-1..+-7} exact dot-product parity with IMMA.S8 fallback."
            )
        if q_norm == "dp4a_4row" and sm_num >= 120:
            warnings.append("On sm_120a+, dp4a runs at 4.0c (0.5x Ada); prefer `--quant transposed_imma_s8` for small-M (M<=4).")
        if sm_num == 75:
            warnings.append("Turing sm_75 guard: check live `has_tensor_cores_live` at runtime and fall back to `dp4a_4row` when false.")
        if sm_num in (120, 121):
            warnings.append("sm_120a/121a note: `vabsdiff4` lowers to 5-inst emulation and `redux.f32` (CREDUX) is unsupported.")
        k_req = 256 if "bmma_168256" in q_norm else (128 if "bmma_88128" in q_norm else (64 if "omma_sf" in q_norm else (32 if q_norm in ("imma_8832_s4", "wgmma_fp8_ws", "wgmma_s8_tma", "tcgen05_s8_tma", "transposed_imma_s8", "hmma_884") else 16)))
        if k_dim is not None and (k_dim <= 0 or k_dim % k_req != 0):
            raise ValueError(f"`rung_isa` ({q_norm}) requires `-K` to be a positive multiple of {k_req} (got {k_dim}).")
    elif op_norm == "attn_prefill":
        q_norm = (quant or "flash_i8").strip().lower()
        if q_norm not in ATTN_PREFILL_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `attn_prefill` (supported: {', '.join(ATTN_PREFILL_MODES)}).")
        if q_norm == "flash_s4" and not (80 <= sm_num <= 89):
            raise ValueError(f"`attn_prefill/flash_s4` requires `sm_80..sm_89` for `IMMA.16864.S4` (got `{sm_norm}`; BAN-08).")
        if q_norm not in ATTN_PREFILL_BIDIR_MODES and q_norm != "dp4a_flash_prefill" and sm_num < 80:
            raise ValueError(f"`attn_prefill` requires `sm_80+` for `IMMA.16832.S8` (got `{sm_norm}`).")
        hd = head_dim if head_dim is not None else 128
        if q_norm == "flash_s4" and hd not in (64, 128):
            raise ValueError(f"`attn_prefill/flash_s4` requires `--head-dim` in {{64, 128}} (`head_dim % 64 == 0`, got {hd}).")
        if q_norm in ATTN_PREFILL_BIDIR_MODES or q_norm == "dp4a_flash_prefill":
            if hd not in (64, 128, 256, 512):
                raise ValueError(f"`attn_prefill/{q_norm}` requires `--head-dim` in {{64, 128, 256, 512}} (got {hd}).")
            if q_norm == "dp4a_flash_prefill":
                scale_norm = (scale_fmt or "ue8m7").strip().lower()
                if scale_norm not in SCALE_FMTS:
                    raise ValueError(f"Unsupported `--scale-fmt` `{scale_fmt}` (supported: {', '.join(SCALE_FMTS)}).")
        elif hd not in (32, 64, 128):
            raise ValueError(f"`attn_prefill` requires `--head-dim` in {{32, 64, 128}} (got {hd}).")
        if q_norm not in ATTN_PREFILL_BIDIR_MODES and q_norm != "dp4a_flash_prefill" and io_norm not in ("fp32", "i8_ue8m7"):
            raise ValueError(f"`attn_prefill/{q_norm}` supports `--io-dtype fp32|i8_ue8m7` only (got `{io_norm}`).")
    elif op_norm == "attn_verify":
        q_res, _ = resolve_quant_alias("attn_verify", quant, sm_num=sm_num)
        q_norm = (q_res or "k5v5_verify").strip().lower()
        if q_norm not in ATTN_VERIFY_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `attn_verify` (supported: {', '.join(ATTN_VERIFY_MODES)}).")
        hd = head_dim if head_dim is not None else 128
        if q_norm in ATTN_VERIFY_PARITY_MAP:
            if io_norm != "fp32" and not (io_norm == "i8_ue8m7" and q_norm in ("k5v5_paged_verify", "k5v5_imma_verify")):
                raise ValueError(f"`attn_verify/{q_norm}` supports `--io-dtype fp32` only (got `{io_norm}`; `i8_ue8m7` supported on `k5v5_paged_verify`/`k5v5_imma_verify`).")
            if q_norm == "k5v5_imma_verify" and sm_num < 80:
                raise ValueError(f"`attn_verify/k5v5_imma_verify` requires `sm_80+` for `IMMA.16832.S8` (got `{sm_norm}`).")
            if hd not in (64, 128, 256, 512):
                raise ValueError(f"`attn_verify/{q_norm}` requires `--head-dim` in {{64, 128, 256, 512}} (got {hd}).")
            pack_norm = (kv_pack or ("paged_4k" if "paged" in q_norm else "planar")).strip().lower()
            if pack_norm not in KV_PACKS:
                raise ValueError(f"Unsupported `--kv-pack` `{kv_pack}` (supported: {', '.join(KV_PACKS)}).")
            scale_norm = (scale_fmt or "ue8m7").strip().lower()
            if scale_norm not in SCALE_FMTS:
                raise ValueError(f"Unsupported `--scale-fmt` `{scale_fmt}` (supported: {', '.join(SCALE_FMTS)}).")
            ptok_norm = page_tokens if page_tokens is not None else (8 if hd == 512 else 32)
            if ptok_norm not in (4, 8, 16, 32, 64, 128):
                raise ValueError(f"`--page-tokens` must be a power of 2 in {{4, 8, 16, 32, 64, 128}} (got {ptok_norm}).")
            if pack_norm == "paged_4k":
                page_geo = compute_paged_4k_geometry(ATTN_VERIFY_PARITY_MAP[q_norm], hd, scale_norm, ptok_norm)
        elif q_norm in ATTN_MLA_SWA_MODES:
            hd = head_dim if head_dim is not None else (512 if q_norm == "mla_decode" else 128)
            if hd not in (64, 128, 256, 512):
                raise ValueError(f"`attn_verify/{q_norm}` requires `--head-dim` in {{64, 128, 256, 512}} (got {hd}).")
            if io_norm != "fp32":
                raise ValueError(f"`attn_verify/{q_norm}` emits FP32 output directly (got `--io-dtype {io_norm}`).")
            pack_norm = (kv_pack or "planar").strip().lower()
            if pack_norm != "planar":
                raise ValueError(f"`attn_verify/{q_norm}` supports `--kv-pack planar` only (got `{kv_pack}`).")
            scale_norm = (scale_fmt or "ue8m7").strip().lower()
            if scale_norm not in SCALE_FMTS:
                raise ValueError(f"Unsupported `--scale-fmt` `{scale_fmt}` (supported: {', '.join(SCALE_FMTS)}).")
            default_exp = "cody_waite" if (q_norm == "mla_decode" and sm_num >= 80) else "hw_ex2"
            exp_norm = (fast_exp or default_exp).strip().lower()
            if exp_norm not in FAST_EXPS:
                raise ValueError(f"Unsupported `--fast-exp` `{fast_exp}` (supported: {', '.join(FAST_EXPS)}).")
            if q_norm == "mla_decode" and sm_num >= 80 and exp_norm != "cody_waite":
                warnings.append(
                    f"`attn_verify/mla_decode` on {sm_norm} uses zero-MUFU IMMA Cody-Waite exp; "
                    f"normalizing `--fast-exp {exp_norm}` -> `cody_waite`."
                )
                exp_norm = "cody_waite"
            ptok_norm = 32
        elif q_norm == "retrieve_2stage":
            if hd not in (64, 128, 256, 512):
                raise ValueError(f"`attn_verify/retrieve_2stage` requires `--head-dim` in {{64, 128, 256, 512}} (got {hd}).")
            pack_norm = (kv_pack or "paged_4k").strip().lower()
            if pack_norm not in KV_PACKS:
                raise ValueError(f"Unsupported `--kv-pack` `{kv_pack}` (supported: {', '.join(KV_PACKS)}).")
            ptok_norm = page_tokens if page_tokens is not None else 32
            if ptok_norm not in (4, 8, 16, 32, 64, 128):
                raise ValueError(f"`--page-tokens` must be a power of 2 in {{4, 8, 16, 32, 64, 128}} (got {ptok_norm}).")
        elif q_norm == "dsa_indexer":
            if k_dim is not None and (k_dim <= 0 or k_dim % 4 != 0):
                raise ValueError(f"`attn_verify/dsa_indexer` requires `-K` (`idx_dim`) to be a positive multiple of 4 (got {k_dim}).")
            ptok_norm = 32
    elif op_norm == "gdn_ssm":
        q_norm = (quant or "delta_decode").strip().lower()
        if q_norm not in GDN_SSM_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `gdn_ssm` (supported: {', '.join(GDN_SSM_MODES)}).")
        if q_norm == "mamba2_ssd_chunk_scan" and states is not None and (int(states) <= 0 or int(states) > 128):
            raise ValueError(f"`gdn_ssm/mamba2_ssd_chunk_scan` supports `--states` in 1..128 (got {states}).")
        if q_norm == "wy_chunk_ozaki2" and k_dim is not None and (k_dim <= 0 or k_dim % 4 != 0):
            raise ValueError(f"`gdn_ssm/wy_chunk_ozaki2` requires `-K` (`dim`) to be a positive multiple of 4 (got {k_dim}).")
        if q_norm == "deferred_rollback" and head_dim is not None and (head_dim <= 0 or head_dim > 256):
            raise ValueError(
                f"`gdn_ssm/deferred_rollback` register state cache supports `--head-dim` in `1..256` (got {head_dim}); "
                "use `delta_decode`/`wy_chunk` for head_dim > 256."
            )
    elif op_norm == "moe_gemm":
        q_norm = (quant or "resident_grouped").strip().lower()
        if q_norm not in MOE_GEMM_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `moe_gemm` (supported: {', '.join(MOE_GEMM_MODES)}).")
        if q_norm == "router_plan_last_cta" and sm_num < 80:
            raise ValueError(f"`moe_gemm/router_plan_last_cta` requires `sm_80+` for `atom.acq_rel.gpu` and `REDUX` (got `{sm_norm}`).")
        if q_norm == "moe_vram_ring_stream":
            if sm_num < 70:
                warnings.append(f"`moe_gemm/moe_vram_ring_stream` on `{sm_norm}` uses volatile+threadfence fallback instead of sm_70+ PTX acquire/release.")
            if k_dim is not None and (k_dim <= 0 or k_dim % 4 != 0):
                raise ValueError(f"`moe_gemm/moe_vram_ring_stream` requires `-K` to be a positive multiple of 4 (got {k_dim}).")
    elif op_norm == "train_bwd":
        q_norm = (quant or "ozaki2_crt_gemm").strip().lower()
        if q_norm not in TRAIN_BWD_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `train_bwd` (supported: {', '.join(TRAIN_BWD_MODES)}).")
        if q_norm in ("ozaki2_crt_gemm", "ozaki3_gemm", "flash_attn_bwd", "gdn_bwd", "lora_fused_gemm") and sm_num < 80:
            raise ValueError(f"`train_bwd/{q_norm}` requires `sm_80+` for `IMMA.16832` (got `{sm_norm}`).")
        if q_norm == "fp8_bwd_2lvl" and sm_num < 89:
            raise ValueError(f"`train_bwd/fp8_bwd_2lvl` requires `sm_89+` for `QMMA.16832.F32.E4M3.E4M3` (got `{sm_norm}`).")
        if (split_k_mode != "off" or d_m_ptr) and q_norm != "fp8_bwd_2lvl":
            raise ValueError(f"`--split-k` / `--d-m-ptr` on `train_bwd` is supported on `fp8_bwd_2lvl` only (got `{q_norm}`).")
        if q_norm == "flash_attn_bwd" and head_dim is not None and int(head_dim) not in (32, 64, 128):
            raise ValueError(f"`train_bwd/flash_attn_bwd` supports `--head-dim` in (32, 64, 128) (got {head_dim}).")
        if q_norm == "lora_fused_gemm" and k_dim is not None and (int(k_dim) <= 0 or int(k_dim) % 32 != 0):
            raise ValueError(f"`train_bwd/lora_fused_gemm` requires `-K` to be a positive multiple of 32 (got {k_dim}).")
        if q_norm == "gdn_bwd" and k_dim is not None and (int(k_dim) <= 0 or int(k_dim) % 32 != 0):
            raise ValueError(f"`train_bwd/gdn_bwd` requires `-K` (`dim_k`) to be a positive multiple of 32 (got {k_dim}).")
        if q_norm == "trit5_bwd_dx" and k_dim is not None and (int(k_dim) <= 0 or int(k_dim) % 5 != 0):
            raise ValueError(f"`train_bwd/trit5_bwd_dx` requires `-K` to be a positive multiple of 5 (got {k_dim}).")
    elif op_norm == "train_opt":
        q_norm = (quant or "adamw_fused").strip().lower()
        if q_norm not in TRAIN_OPT_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `train_opt` (supported: {', '.join(TRAIN_OPT_MODES)}).")
    elif op_norm == "sublayer_l2":
        q_norm = (quant or "cuda_graph_while").strip().lower()
        if q_norm not in SUBLAYER_L2_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `sublayer_l2` (supported: {', '.join(SUBLAYER_L2_MODES)}).")
        if q_norm == "cuda_graph_while" and sm_num < 70:
            raise ValueError(f"`sublayer_l2/cuda_graph_while` requires CUDA 12.4+ Graph Conditionals (`sm_70+`; got `{sm_norm}`).")
        if q_norm in ("ring_poll_ctrl", "ring_commit_ctrl") and sm_num < 70:
            warnings.append(f"`sublayer_l2/{q_norm}` on `{sm_norm}` uses volatile+threadfence_system fallback instead of sm_70+ PTX acquire/release.")
        if q_norm in ("gate_up_act_i8out", "down_resadd_norm"):
            if n_dim is not None and (n_dim <= 0 or n_dim % 128 != 0):
                raise ValueError(f"`sublayer_l2/{q_norm}` requires `-N` to be a positive multiple of 128 (got {n_dim}).")
            if k_dim is not None and (k_dim <= 0 or k_dim % 4 != 0):
                raise ValueError(f"`sublayer_l2/{q_norm}` requires `-K` to be a positive multiple of 4 (got {k_dim}).")
    elif op_norm == "embed":
        q_norm = (quant or "embed_quant_lookup").strip().lower()
        if q_norm not in EMBED_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `embed` (supported: {', '.join(EMBED_MODES)}).")
        if k_dim is not None:
            k_req = 128 if io_norm != "fp32" else 4
            if k_dim <= 0 or k_dim % k_req != 0:
                raise ValueError(f"`embed/{q_norm}` (`--io-dtype {io_norm}`) requires `-K` to be a positive multiple of {k_req} (got {k_dim}).")
    elif op_norm == "sample":
        if io_norm != "fp32":
            raise ValueError(f"`sample` supports `--io-dtype fp32` only (got `{io_norm}`).")
        q_norm = (quant or "sample_topkp_minp").strip().lower()
        if q_norm not in SAMPLE_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `sample` (supported: {', '.join(SAMPLE_MODES)}).")
        if threads is not None and threads > 256:
            raise ValueError(f"`sample` supports `--threads <= 256` (got {threads}).")
    elif op_norm == "spec_ctrl":
        if io_norm != "fp32":
            raise ValueError(f"`spec_ctrl` supports `--io-dtype fp32` only (got `{io_norm}`).")
        q_norm = (quant or "spec_accept_reject").strip().lower()
        if q_norm not in SPEC_CTRL_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `spec_ctrl` (supported: {', '.join(SPEC_CTRL_MODES)}).")
    elif op_norm == "vision":
        if io_norm != "fp32":
            raise ValueError(f"`vision` supports `--io-dtype fp32` only (got `{io_norm}`).")
        q_norm = (quant or "patch_embed_conv").strip().lower()
        if q_norm not in VISION_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `vision` (supported: {', '.join(VISION_MODES)}).")
        if q_norm == "mrope_2d" and head_dim is not None and (int(head_dim) <= 0 or int(head_dim) % 2 != 0):
            raise ValueError(f"`vision/mrope_2d` requires even positive `--head-dim` (got {head_dim}).")
    elif op_norm == "collective":
        if io_norm != "fp32":
            raise ValueError(f"`collective` supports `--io-dtype fp32` only (got `{io_norm}`).")
        q_norm = (quant or "allreduce_1shot_2shot").strip().lower()
        if q_norm not in COLLECTIVE_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `collective` (supported: {', '.join(COLLECTIVE_MODES)}).")
    elif op_norm == "dequant_tile":
        if io_norm != "fp32":
            raise ValueError(f"`dequant_tile` supports `--io-dtype fp32` only (got `{io_norm}`).")
        q_norm = (quant or "bf16").strip().lower()
        if q_norm not in DEQUANT_TILE_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `dequant_tile` (supported: {', '.join(DEQUANT_TILE_MODES)}).")
    elif op_norm == "block_ldlq":
        if io_norm != "fp32":
            raise ValueError(f"`block_ldlq` supports `--io-dtype fp32` only (got `{io_norm}`).")
        q_norm = (quant or "step_tile16").strip().lower()
        if q_norm not in BLOCK_LDLQ_MODES:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `block_ldlq` (supported: {', '.join(BLOCK_LDLQ_MODES)}).")
    elif experimental_capmerc_e0m3:
        raise ValueError("`--experimental-capmerc-e0m3` is only valid with `--op rung_isa --quant omma_sf_nvfp4` on `sm_120a`/`sm_121a`.")
    elif op_norm == "norm_quant":
        e_norm = (epilogue or "rmsnorm_quant").strip().lower()
        if e_norm not in NORM_EPILOGUES:
            raise ValueError(
                f"Unsupported `--epilogue` `{epilogue}` for `norm_quant` (supported: {', '.join(NORM_EPILOGUES)})."
            )
        if io_norm != "fp32" and e_norm not in ("fwht128_quant", "fwht128_quant_s4", "rmsnorm_quant", "rmsnorm_quant_fp8", "rmsnorm_quant_fp4", "layernorm_quant", "qknorm_rope_kvstore", "qknorm_rope_q_quant", "gated_attn_sigmoid", "mtp_fuse_hidden_embed", "ue8m7_to_row_i8"):
            raise ValueError(
                f"`--io-dtype {io_norm}` on `norm_quant` requires `--epilogue fwht128_quant|fwht128_quant_s4|rmsnorm_quant|rmsnorm_quant_fp8|rmsnorm_quant_fp4|layernorm_quant|qknorm_rope_kvstore|qknorm_rope_q_quant|gated_attn_sigmoid|mtp_fuse_hidden_embed|ue8m7_to_row_i8` (got `{e_norm}`)."
            )
        if e_norm == "ue8m7_to_row_i8":
            if io_dtype is None:
                io_norm = "i8_ue8m7"
            elif io_norm != "i8_ue8m7":
                raise ValueError(f"`norm_quant/ue8m7_to_row_i8` requires `--io-dtype i8_ue8m7` (got `{io_norm}`).")
        if io_norm == "i16_ue8m7" and e_norm in ("gated_attn_sigmoid", "mtp_fuse_hidden_embed"):
            raise ValueError(f"`norm_quant/{e_norm}` supports `--io-dtype fp32|i8_ue8m7` only (got `{io_norm}`).")
        if io_norm != "fp32" and e_norm == "qknorm_rope_kvstore" and quant is None:
            raise ValueError("`--io-dtype` on `norm_quant/qknorm_rope_kvstore` requires an explicit KV `--quant` codec.")
        if e_norm == "qknorm_rope_kvstore":
            if quant is not None:
                q_res, _ = resolve_quant_alias("attn_decode", quant, sm_num=sm_num)
                q_kv = (q_res or "k5v5_kv").strip().lower()
                if q_kv not in ("q8_kv", "k5v5_kv", "k5v4_kv", "k4v4_kv", "k4v3_kv", "k4v2_kv", "k3v3_kv"):
                    raise ValueError(f"`norm_quant/qknorm_rope_kvstore` unsupported KV codec `{quant}`.")
                sf_norm = (scale_fmt or "ue8m7").strip().lower()
                if sf_norm not in SCALE_FMTS:
                    raise ValueError(f"Unsupported `--scale-fmt` `{scale_fmt}` (supported: {', '.join(SCALE_FMTS)}).")
                pk_norm = (kv_pack or "planar").strip().lower()
                if pk_norm not in KV_PACKS:
                    raise ValueError(f"Unsupported `--kv-pack` `{kv_pack}` (supported: {', '.join(KV_PACKS)}).")
                validate_kv_producer_math(q_kv, post_rope_reloc=False)
                q_norm = q_kv
                pack_norm = pk_norm
                scale_norm = sf_norm
                ptok_norm = page_tokens if page_tokens is not None else 32
                if ptok_norm not in (4, 8, 16, 32, 64, 128):
                    raise ValueError(f"`--page-tokens` must be a power of 2 in {{4, 8, 16, 32, 64, 128}} (got {ptok_norm}).")
            else:
                validate_kv_producer_math("q8_kv", post_rope_reloc=False)
        elif e_norm == "k5v5_post_rope_reloc":
            sf_norm = (scale_fmt or "ue8m7").strip().lower()
            if sf_norm not in SCALE_FMTS:
                raise ValueError(f"Unsupported `--scale-fmt` `{scale_fmt}` (supported: {', '.join(SCALE_FMTS)}).")
            pk_norm = (kv_pack or "planar").strip().lower()
            if pk_norm not in KV_PACKS:
                raise ValueError(f"Unsupported `--kv-pack` `{kv_pack}` (supported: {', '.join(KV_PACKS)}).")
            validate_kv_producer_math("k5v5_kv", is_pure_rope=True, post_rope_reloc=True)
            q_norm = "k5v5_kv"
            pack_norm = pk_norm
            scale_norm = sf_norm
            ptok_norm = page_tokens if page_tokens is not None else 32
            if ptok_norm not in (4, 8, 16, 32, 64, 128):
                raise ValueError(f"`--page-tokens` must be a power of 2 in {{4, 8, 16, 32, 64, 128}} (got {ptok_norm}).")
        if k_dim is not None:
            if e_norm in ("qknorm_rope_kvstore", "qknorm_rope_q_quant", "k5v5_post_rope_reloc"):
                if k_dim not in (64, 128, 256, 512):
                    raise ValueError(f"`norm_quant` (`{e_norm}`) requires `-K` (head_dim) in {{64, 128, 256, 512}} (got {k_dim}).")
            elif e_norm == "rowstats_regcache":
                if k_dim <= 0 or k_dim > 512 or k_dim % 8 != 0:
                    raise ValueError(
                        f"`norm_quant` (`rowstats_regcache`) requires `-K` (C) in (0, 512] and a multiple of 8 (got {k_dim})."
                    )
            else:
                align_req = 256 if e_norm == "rhad256_quant" else (
                    128 if e_norm in ("rmsnorm_fwht_quant", "fwht128_quant", "fwht128_quant_s4", "kronecker_fwht_quant", "flatquant_kron_quant", "residual_bias_cast") else (
                        64 if e_norm == "rmsnorm_quant_fp4" else 4
                    )
                )
                if k_dim <= 0 or k_dim % align_req != 0:
                    raise ValueError(
                        f"`norm_quant` ({e_norm}) requires `-K` (hidden dim D) to be a positive multiple of {align_req} (got {k_dim})."
                    )
    elif op_norm == "attn_decode":
        q_res, _ = resolve_quant_alias("attn_decode", quant, sm_num=sm_num)
        q_norm = (q_res or "q8_kv").strip().lower()
        if q_norm not in ATTN_QUANTS:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `attn_decode` (supported: {', '.join(ATTN_QUANTS)}).")
        hd = head_dim if head_dim is not None else (256 if q_norm == "bmma_1b_screen" else (512 if q_norm == "mla_decode" else 128))
        if hd not in (64, 128, 256, 512):
            raise ValueError(f"`attn_decode` requires `--head-dim` in {{64, 128, 256, 512}} (got {hd}).")
        if q_norm in ATTN_MLA_SWA_MODES:
            if io_norm != "fp32":
                raise ValueError(f"`attn_decode/{q_norm}` emits FP32 output directly (got `--io-dtype {io_norm}`).")
            pack_norm = (kv_pack or "planar").strip().lower()
            if pack_norm != "planar":
                raise ValueError(f"`attn_decode/{q_norm}` supports `--kv-pack planar` only (got `{kv_pack}`).")
            scale_norm = (scale_fmt or "ue8m7").strip().lower()
            if scale_norm not in SCALE_FMTS:
                raise ValueError(f"Unsupported `--scale-fmt` `{scale_fmt}` (supported: {', '.join(SCALE_FMTS)}).")
            default_exp = "cody_waite" if (q_norm == "mla_decode" and sm_num >= 80) else "hw_ex2"
            exp_norm = (fast_exp or default_exp).strip().lower()
            if exp_norm not in FAST_EXPS:
                raise ValueError(f"Unsupported `--fast-exp` `{fast_exp}` (supported: {', '.join(FAST_EXPS)}).")
            if q_norm == "mla_decode" and sm_num >= 80 and exp_norm != "cody_waite":
                warnings.append(
                    f"`attn_decode/mla_decode` on {sm_norm} uses zero-MUFU IMMA Cody-Waite exp; "
                    f"normalizing `--fast-exp {exp_norm}` -> `cody_waite`."
                )
                exp_norm = "cody_waite"
            ptok_norm = 32
        elif q_norm == "bmma_1b_screen":
            if io_norm != "fp32":
                raise ValueError("`attn_decode/bmma_1b_screen` emits int32 coarse scores directly (omit `--io-dtype`).")
            if kv_pack and kv_pack.strip().lower() != "planar":
                raise ValueError("`attn_decode/bmma_1b_screen` uses native 1-bit bit-plane layout (omit `--kv-pack`).")
            if sm_num in (80, 86, 87, 88, 89) and hd not in (256, 512):
                warnings.append(
                    f"`bmma_1b_screen` on {sm_norm} uses portable SWAR `__popc` for `--head-dim {hd}` "
                    "(use `--head-dim 256` or `512` for native `BMMA.168256.XOR.POPC`)."
                )
            elif sm_num not in (80, 86, 87, 88, 89):
                warnings.append(
                    f"{sm_norm} has no native `BMMA.168256.XOR.POPC` (KB BAN-08: sm_90a has AND-only, sm_100a/120a have no BMMA); "
                    "routing to coalesced SWAR `__popc` fallback."
                )
        elif q_norm == "dsa_sparse_attn":
            if io_norm != "fp32":
                raise ValueError(f"`attn_decode/dsa_sparse_attn` emits FP32 output directly (got `--io-dtype {io_norm}`).")
            pack_norm = "planar"
            scale_norm = "ue8m7"
            exp_norm = "cody_waite"
            ptok_norm = 32
        else:
            if io_norm not in ("fp32", "i8_ue8m7"):
                raise ValueError(
                    f"`attn_decode` supports `--io-dtype fp32|i8_ue8m7` (got `{io_norm}`)."
                )
            pack_norm = (kv_pack or "planar").strip().lower()
            if pack_norm not in KV_PACKS:
                raise ValueError(f"Unsupported `--kv-pack` `{kv_pack}` (supported: {', '.join(KV_PACKS)}).")
            default_sf = "f16" if q_norm in ("q8_kv", "k4v4_kv") else "ue8m7"
            scale_norm = (scale_fmt or default_sf).strip().lower()
            if scale_norm not in SCALE_FMTS:
                raise ValueError(f"Unsupported `--scale-fmt` `{scale_fmt}` (supported: {', '.join(SCALE_FMTS)}).")
            exp_norm = (fast_exp or "hw_ex2").strip().lower()
            if exp_norm not in FAST_EXPS:
                raise ValueError(f"Unsupported `--fast-exp` `{fast_exp}` (supported: {', '.join(FAST_EXPS)}).")
            if q_norm in ("k4v3_kv", "k4v2_kv", "k3v3_kv"):
                warnings.append(
                    f"KB ACCURACY WARN ({q_norm}): <4-bit V cache risks elevated V_rL2 drift (0.15-0.37) and "
                    "long-context repetition loops at 16K-64K; prefer `k5v4_kv` or `k4v4_kv` unless VRAM-constrained."
                )
            if pack_norm == "paged_4k":
                ptok_norm = page_tokens if page_tokens is not None else (8 if hd == 512 else (32 if q_norm in ("k5v4_kv", "k4v3_kv") else 64))
                if ptok_norm not in (4, 8, 16, 32, 64, 128):
                    raise ValueError(f"`--page-tokens` must be a power of 2 in {{4, 8, 16, 32, 64, 128}} (got {ptok_norm}).")
                page_geo = compute_paged_4k_geometry(q_norm, hd, scale_norm, ptok_norm)
                if page_geo["pad_waste_pct"] > 5.0:
                    warnings.append(
                        f"KB 4 KiB ALIGNMENT WARN ({q_norm} @ D={hd}, page_tokens={ptok_norm}): "
                        f"used={page_geo['used_bytes']}B -> page={page_geo['page_bytes']}B "
                        f"({page_geo['pad_waste_pct']}% pad waste); consider `k5v4_kv`/`k4v4_kv` or tuning `--page-tokens`."
                    )
            else:
                ptok_norm = 32
    elif op_norm == "moe_route":
        if io_norm != "fp32":
            raise ValueError(f"`moe_route` supports `--io-dtype fp32` only (got `{io_norm}`).")
        e_norm = (epilogue or "topk_softmax").strip().lower()
        if e_norm not in MOE_EPILOGUES:
            raise ValueError(
                f"Unsupported `--epilogue` `{epilogue}` for `moe_route` (supported: {', '.join(MOE_EPILOGUES)})."
            )
        tk = top_k if top_k is not None else 2
        if tk < 1 or tk > 8:
            raise ValueError(f"`moe_route` requires `--top-k` in [1, 8] (got {tk}).")
    elif op_norm == "lm_head_screen":
        if io_norm != "fp32":
            raise ValueError(f"`lm_head_screen` supports `--io-dtype fp32` only (got `{io_norm}`).")
        q_norm = (quant or "q8_cert").strip().lower()
        if q_norm not in LM_HEAD_QUANTS:
            raise ValueError(
                f"Unsupported `--quant` `{quant}` for `lm_head_screen` (supported: {', '.join(LM_HEAD_QUANTS)})."
            )
        if k_dim is not None and (k_dim <= 0 or k_dim % 32 != 0):
            raise ValueError(f"`lm_head_screen` requires `-K` to be a positive multiple of 32 (got {k_dim}).")
    elif op_norm == "trellis_dp":
        if io_norm != "fp32":
            raise ValueError(f"`trellis_dp` supports `--io-dtype fp32` only (got `{io_norm}`).")
        e_norm = (epilogue or "prmt_fp32").strip().lower()
        if e_norm not in TRELLIS_DP_EPILOGUES:
            raise ValueError(
                f"Unsupported `--epilogue` `{epilogue}` for `trellis_dp` (supported: {', '.join(TRELLIS_DP_EPILOGUES)})."
            )
        st_n = states if states is not None else 64
        if st_n not in (16, 32, 64):
            raise ValueError(f"`trellis_dp` requires `--states` in {{16, 32, 64}} (got {st_n}).")
        steps_n = steps if steps is not None else 32
        if steps_n < 4 or steps_n > 64:
            raise ValueError(f"`trellis_dp` requires `--steps` in [4, 64] (got {steps_n}).")
        if e_norm == "vabsdiff4_int" and sm_num >= 120:
            warnings.append(
                f"`{sm_norm}` note: `vabsdiff4` is software-emulated by `ptxas` (`2x VIMNMX.U8x4 + VIADD.U8x4 + IDP.4A.U8.U8`; "
                "5 insts when `b==0`). For unsigned byte sums (`b==0`), use `byte_sum_u8x4` (`dp4a.u32.u32(x, 0x01010101u, 0)`)."
            )
    elif op_norm == "imma_s4":
        q_norm = (quant or "w4a4").strip().lower()
        oe_norm = (out_epilogue or "plain").strip().lower()
        if sm_num < 75:
            raise ValueError(
                f"`--op imma_s4` requires `IMMA.8832.S4` (`sm_75`) or `IMMA.16864.S4` (`sm_80..sm_89`); `{sm_norm}` is unsupported "
                "(use `--op gemv` on sm_61/sm_70)."
            )
        if sm_num >= 90:
            raise ValueError(
                f"`--op imma_s4` is FORBIDDEN on `{sm_norm}` (KB BAN-08: NVIDIA removed `IMMA.16864.S4` on sm_90a+, "
                "causing silent ptxas CALL/LOP3 emulation). Use `--op imma` (`IMMA.16832.S8`) or Blackwell `OMMA.SF` FP4/E0M3."
            )
        if q_norm not in IMMA_S4_QUANTS:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `imma_s4` (supported: {', '.join(IMMA_S4_QUANTS)}).")
        if oe_norm not in IMMA_S4_OUT_EPILOGUES:
            raise ValueError(
                f"Unsupported `--out-epilogue` `{out_epilogue}` for `imma_s4` (supported: {', '.join(IMMA_S4_OUT_EPILOGUES)})."
            )
        if sm_num == 75:
            if q_norm != "w4a4" or oe_norm != "plain" or io_norm != "fp32" or split_k_mode != "off" or d_m_ptr:
                raise ValueError(
                    "`--op imma_s4` on Turing `sm_75` (`IMMA.8832.S4`) supports strictly `w4a4`, `plain`, `fp32`, "
                    "without `--split-k` or `--d-m-ptr`."
                )
            if k_dim is not None and (k_dim < 32 or k_dim % 32 != 0):
                raise ValueError(f"`imma_s4` (`sm_75` `IMMA.8832.S4`) requires `-K` >= 32 and a multiple of 32 (got {k_dim}).")
            warnings.append(
                "Turing sm_75 guard: `IMMA.8832.S4` requires runtime `has_tensor_cores_live` check (fall back to `dp4a_4row` when false)."
            )
        else:
            if oe_norm in ("silu_i8out", "sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial") and io_norm != "fp32":
                raise ValueError(f"`--out-epilogue {oe_norm}` emits its own output directly (omit `--io-dtype`).")
            if oe_norm in ("sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial", "resadd") and split_k_mode != "off":
                raise ValueError(f"`--out-epilogue {oe_norm}` does not support `--split-k` yet (use `plain`, `fwht128_out`, or `silu_i8out`).")
            if oe_norm in ("silu_i8out", "sqrelu_i8out", "gelu_i8out", "i8_o8") and n_dim is not None and (n_dim <= 0 or n_dim % 128 != 0):
                raise ValueError(f"`imma_s4` ({oe_norm}) requires `-N` to be a multiple of 128 (got {n_dim}).")
            min_k = 256 if q_norm == "w4a4_keeper" else 128
            if k_dim is not None and (k_dim < min_k or k_dim % 128 != 0):
                raise ValueError(f"`imma_s4` ({q_norm}) requires `-K` >= {min_k} and a multiple of 128 (got {k_dim}).")
            if q_norm == "w2a4":
                warnings.append(
                    "KB TIP (w2a4): SW 1-IMAD `s2->s4` unpack runs cleanly with 0 LUT/0 SHFL; for symmetric signed weights "
                    "on sm_75..sm_89, optional post-audit `0x83b` ELF LDSM S2->S4 patching unlocks ~250 TOPS (see KB `hw-ldsm-s4-to-s8-and-s2-to-s4-unpack-and-disasm-trap`)."
                )
    else:  # imma
        q_res, _ = resolve_quant_alias("imma", quant, sm_num=sm_num)
        q_norm = (q_res or "int8").strip().lower()
        if q_norm == "dp4a_tiled_gemm":
            oe_norm = (out_epilogue or "plain").strip().lower()
            if oe_norm != "plain" or io_norm != "fp32" or part_norm != "fp32" or split_k_mode != "off" or d_m_ptr:
                raise ValueError("`imma/dp4a_tiled_gemm` supports `--out-epilogue plain --io-dtype fp32` without Split-K/`d_m_ptr`.")
            if k_dim is not None and (k_dim <= 0 or k_dim % 4 != 0):
                raise ValueError(f"`imma/dp4a_tiled_gemm` requires `-K` to be a positive multiple of 4 (got {k_dim}).")
        elif sm_num < 75:
            raise ValueError(
                f"`--op imma` requires INT8 Tensor Cores (`sm_75+`); `{sm_norm}` has no IMMA unit. "
                "Use `--op imma --quant dp4a_tiled_gemm` or `--op gemv` (`dp4a`) on `sm_61`/`sm_70`."
            )
        if q_norm not in IMMA_QUANTS:
            raise ValueError(f"Unsupported `--quant` `{quant}` for `imma` (supported: {', '.join(IMMA_QUANTS)}).")
        oe_norm = (out_epilogue or "plain").strip().lower()
        if oe_norm not in IMMA_OUT_EPILOGUES:
            raise ValueError(
                f"Unsupported `--out-epilogue` `{out_epilogue}` for `imma` (supported: {', '.join(IMMA_OUT_EPILOGUES)})."
            )
        if q_norm == "dp4a_tiled_gemm":
            pass
        elif q_norm in ("nvfp4_qmma", "mxfp8", "fp8_e4m3_b128", "fp8_e5m2_b128") and sm_num < 89:
            raise ValueError(
                f"`imma/{q_norm}` requires native `QMMA.16832.F32` FP8 Tensor Cores (`sm_89+`); `{sm_norm}` is unsupported. "
                "On `sm_61..sm_86`, repack weights via `--op repack --quant w8a8_g128` (or use `--quant nvfp4_k16` on `sm_80+`)."
            )
        if (q_norm in ("nvfp4_k16", "nvfp4_2limb_f16", "nvfp4_macro128") or q_norm in GGUF_QUANTS or q_norm in EXL3_FITQ2_VDICT_QUANTS or q_norm in PARETO_R9_QUANTS) and sm_num < 80:
            raise ValueError(
                f"`imma/{q_norm}` requires `sm_80+` (got `{sm_norm}`; use `--op gemv` on `sm_61..sm_75`)."
            )
        if q_norm == "nvfp4_2limb_f16":
            if sm_num >= 90:
                raise ValueError(
                    f"`imma/nvfp4_2limb_f16` targets pre-Blackwell `sm_80..sm_89` HMMA; on `{sm_norm}` use native FP4 TC (`OMMA.SF`/`UTCOMMA`)."
                )
            if m_dim is not None and (m_dim <= 0 or m_dim > 4):
                raise ValueError(f"`imma/nvfp4_2limb_f16` packs 2 FP16 limbs into 8 HMMA cols (`-M` in 1..4; got {m_dim}).")
            warnings.append(
                "CONDITIONAL (nvfp4_2limb_f16): uses exact register FP16 unpack + 2-limb HMMA.16816 (0 __constant__ LUT, 8-warp Split-K). "
                "For strict Pure-INT (`0 HMMA`), use `nvfp4_k16` or `nvfp4_macro128`."
            )
        if q_norm in PLANAR_IMMA_QUANTS:
            if sm_num < 80:
                raise ValueError(f"`imma/{q_norm}` requires `sm_80+` for SwapAB `cp.async` + `m16n8k32`/`IMMA.SP` (got `{sm_norm}`).")
            if oe_norm != "plain" or io_norm != "fp32" or part_norm != "fp32":
                raise ValueError(f"`imma/{q_norm}` supports `--out-epilogue plain --io-dtype fp32 --part-dtype fp32` only.")
            if split_k_mode == "streamk":
                raise ValueError(f"`--split-k streamk` is not supported on planar `imma/{q_norm}` (use `off` or `--split-k <S>` on `sp_2to4_s8`).")
            if d_m_ptr:
                raise ValueError(f"`--d-m-ptr` is not supported on planar `imma/{q_norm}`.")
            if split_k_mode != "off" and q_norm != "sp_2to4_s8":
                raise ValueError(f"`--split-k` on planar `imma` is supported on `sp_2to4_s8` only (got `{q_norm}`).")
            if group_m is not None and (group_m & (group_m - 1)) != 0:
                raise ValueError(f"`imma/{q_norm}` requires power-of-two `--group-m` (got {group_m}).")
            if k_dim is not None and (k_dim <= 0 or k_dim % 64 != 0):
                raise ValueError(f"`imma/{q_norm}` requires `-K` to be a positive multiple of 64 (got {k_dim}).")
        elif q_norm in MODERN_IMMA_QUANTS:
            allow_i8 = q_norm in ("nvfp4_k16", "fp8_e4m3_b128")
            if oe_norm != "plain" or split_k_mode != "off" or d_m_ptr or (io_norm != "fp32" and not (allow_i8 and io_norm == "i8_ue8m7")):
                raise ValueError(
                    f"`imma/{q_norm}` currently supports `--out-epilogue plain --io-dtype fp32` without Split-K/`d_m_ptr` "
                    "(or `--io-dtype i8_ue8m7` on `nvfp4_k16`/`fp8_e4m3_b128`)."
                )
            if allow_i8 and io_norm == "i8_ue8m7" and n_dim is not None and (n_dim <= 0 or n_dim % 128 != 0):
                raise ValueError(f"`imma/{q_norm} --io-dtype i8_ue8m7` requires `-N` to be a positive multiple of 128 (got {n_dim}).")
            k_align = 64 if q_norm in ("nvfp4_k16", "nvfp4_2limb_f16") else 128
            if k_dim is not None and (k_dim <= 0 or k_dim % k_align != 0):
                raise ValueError(f"`imma` ({q_norm}) requires `-K` to be a positive multiple of {k_align} (got {k_dim}).")
        elif q_norm in GGUF_QUANTS:
            if oe_norm not in ("plain", "fwht128_out"):
                raise ValueError(f"`imma/{q_norm}` supports `--out-epilogue plain|fwht128_out` (got `{oe_norm}`).")
            if (oe_norm == "fwht128_out" or io_norm != "fp32" or split_k_mode != "off") and n_dim is not None and (n_dim <= 0 or n_dim % 128 != 0):
                raise ValueError(f"`imma/{q_norm}` with `{oe_norm}` / `{io_norm}` / Split-K requires `-N` to be a multiple of 128 (got {n_dim}).")
            k_align = GGUF_BLOCK_ELEMS[q_norm]
            if k_dim is not None and (k_dim <= 0 or k_dim % k_align != 0):
                raise ValueError(f"`imma` ({q_norm}) requires `-K` to be a positive multiple of {k_align} (got {k_dim}).")
        elif q_norm in PARETO_R9_QUANTS:
            io_norm = "i8_ue8m7"
            if oe_norm != "plain" or split_k_mode != "off" or d_m_ptr:
                raise ValueError(f"`imma/{q_norm}` supports `--out-epilogue plain --io-dtype i8_ue8m7` without Split-K/`d_m_ptr`.")
            if q_norm in ("iq1_kt", "iq2_kt", "iq3_kt", "iq4_kt", "iq3_nt", "iq4_nt", "formau1"):
                k_align = 256
            elif q_norm == "leech24_g24_2b":
                k_align = 96
            elif q_norm in ("int6_g128_peel", "int7_g128_peel", "w8_w4_ksplit_6p125b", "w8_w4_ksplit_7p125b", "w8_w4_ksplit_7p625b", "aqlm_2cb_1p5b", "aqlm_2cb_2b", "vptq_res_1p5b", "vptq_res_2b"):
                k_align = 128
            else:
                k_align = 32
            if k_dim is not None and (k_dim <= 0 or k_dim % k_align != 0):
                raise ValueError(f"`imma` ({q_norm}) requires `-K` to be a positive multiple of {k_align} (got {k_dim}).")
        elif q_norm in EXL3_FITQ2_VDICT_QUANTS:
            if oe_norm in ("sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial") and io_norm != "fp32":
                raise ValueError(f"`--out-epilogue {oe_norm}` emits its own output directly (omit `--io-dtype`).")
            if oe_norm in ("sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial", "resadd") and split_k_mode != "off":
                raise ValueError(f"`--out-epilogue {oe_norm}` does not support `--split-k` yet (use `plain` or `fwht128_out`).")
            k_align = 512 if q_norm == "plain8_g512" else 64
            if k_dim is not None and (k_dim <= 0 or k_dim % k_align != 0):
                raise ValueError(f"`imma` ({q_norm}) requires `-K` to be a positive multiple of {k_align} (got {k_dim}).")
            if (oe_norm in ("fwht128_out", "sqrelu_i8out", "gelu_i8out", "i8_o8") or io_norm != "fp32") and n_dim is not None and (n_dim <= 0 or n_dim % 128 != 0):
                raise ValueError(f"`imma` ({q_norm}) with `{oe_norm}` / `{io_norm}` requires `-N` to be a multiple of 128 (got {n_dim}).")
        else:
            if q_norm in IMMA_SWAPAB_ONLY_QUANTS and sm_num < 80:
                raise ValueError(
                    f"`imma/{q_norm}` uses sm_80+ SwapAB `cp.async` + `m16n8k32` (not available on `{sm_norm}`). "
                    "Use `sm_80+` or `--quant int8|q8_0p|q4_0|mxfp4` on `sm_75`."
                )
            if q_norm in ("q4_0", "q8_0p") and oe_norm != "plain":
                raise ValueError(
                    f"`--out-epilogue {oe_norm}` is unsupported on classic quant `imma/{q_norm}` "
                    "(supports `--out-epilogue plain` with `--io-dtype fp32|i8_ue8m7`)."
                )
            if (oe_norm != "plain" or io_norm != "fp32") and (sm_num < 80 or q_norm not in _SWAPAB_SPEC):
                raise ValueError(
                    f"`--out-epilogue {oe_norm}` / `--io-dtype {io_norm}` requires `sm_80+` with a SwapAB quant "
                    f"(`int8` or {', '.join(IMMA_SWAPAB_ONLY_QUANTS)})."
                )
            if oe_norm in ("sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial") and io_norm != "fp32":
                raise ValueError(f"`--out-epilogue {oe_norm}` emits its own output directly (omit `--io-dtype`).")
            if oe_norm in ("sqrelu_i8out", "gelu_i8out", "i8_o8", "argmax_partial", "resadd") and split_k_mode != "off":
                raise ValueError(f"`--out-epilogue {oe_norm}` does not support `--split-k` yet (use `plain` or `fwht128_out`).")
            if oe_norm in ("sqrelu_i8out", "gelu_i8out", "i8_o8") and n_dim is not None and (n_dim <= 0 or n_dim % 128 != 0):
                raise ValueError(f"`imma` ({oe_norm}) requires `-N` to be a multiple of 128 (got {n_dim}).")
            k_align = 128 if q_norm == "int4_g128" else (64 if sm_num >= 80 else 32)
            if k_dim is not None and (k_dim <= 0 or k_dim % k_align != 0):
                raise ValueError(f"`imma` ({q_norm}) on {sm_norm} requires `-K` to be a positive multiple of {k_align} (got {k_dim}).")

    return {
        "op_norm": op_norm,
        "sm_norm": sm_norm,
        "sm_num": sm_num,
        "caps_source": caps_source,
        "hw_features": hw_features,
        "max_regs_per_sm": max_regs_per_sm,
        "max_warps_per_sm": max_warps_per_sm,
        "max_ctas_per_sm": max_ctas_per_sm,
        "max_smem_per_sm": max_smem_per_sm,
        "reserved_smem_bytes": reserved_smem_bytes,
        "smem_align_bytes": smem_align_bytes,
        "max_barriers_per_sm": max_barriers_per_sm,
        "max_smem_per_block": max_smem_per_block,
        "smem_cap_bytes": smem_cap_bytes,
        "eff_sm_count": eff_sm_count,
        "eff_l2_mb": eff_l2_mb,
        "eff_vram_gb": eff_vram_gb,
        "geom_source": geom_source,
        "split_kv_mode": split_kv_mode,
        "split_k_mode": split_k_mode,
        "q_norm": q_norm,
        "e_norm": e_norm,
        "oe_norm": oe_norm,
        "io_norm": io_norm,
        "part_norm": part_norm,
        "pack_norm": pack_norm,
        "ptok_norm": ptok_norm,
        "scale_norm": scale_norm,
        "exp_norm": exp_norm,
        "page_geo": page_geo,
        "hd": hd,
        "tk": tk,
        "st_n": st_n,
        "steps_n": steps_n,
        "warnings": warnings,
    }
