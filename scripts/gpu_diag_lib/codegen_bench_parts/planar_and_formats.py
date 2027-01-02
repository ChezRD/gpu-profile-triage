from __future__ import annotations

from typing import Any

from ..codegen_policy import EXT_GEMV_SPECS
from .common import load_bench_tmpl


def _bench_planar_imma(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    quant = str(plan["quant"])
    bm = int(cand["bm"])
    bn = int(cand["bn"])
    threads = int(cand["threads"])
    m_def = int(plan.get("m_dim") or 64)
    n_def = int(plan.get("n_dim") or 128)
    k_def = int(plan.get("k_dim") or 256)
    split_active = bool(plan.get("split_active")) and quant == "sp_2to4_s8"
    s_def = max(2, int((plan.get("wave_plan") or {}).get("n_splits") or 4)) if split_active else 1

    common_top = load_bench_tmpl("bench_gemm.cu.tmpl", "planar_imma_sp_2to4", P0=m_def, P1=n_def, P2=k_def, P3=s_def, P4=bn - 1, P5=bn, P6=bm - 1, P7=bm, P8=threads)
    if quant == "sp_2to4_s8":
        if split_active:
            launch_part = load_bench_tmpl("bench_gemm.cu.tmpl", "planar_imma_mxfp6", P0=bn - 1, P1=bn, P2=bm - 1, P3=bm, P4=threads - 1, P5=threads, P6=kname, P7=kname, P8=kname, P9=kname, P10=kname, P11=kname)
        else:
            launch_part = rf'''
    for (int i = 0; i < warmup; ++i) {kname}<<<grid, block>>>(dW, dE, reinterpret_cast<const uint4*>(dX), dSa, dSb, dC, M, N, K);
    CG_CK(cudaDeviceSynchronize());
    for (int i = 0; i < iters; ++i) {{
        CG_CK(cudaEventRecord(e0));
        {kname}<<<grid, block>>>(dW, dE, reinterpret_cast<const uint4*>(dX), dSa, dSb, dC, M, N, K);
        CG_CK(cudaEventRecord(e1)); CG_CK(cudaEventSynchronize(e1));
        float ms = 0.0f; CG_CK(cudaEventElapsedTime(&ms, e0, e1)); best_ms = std::fmin(best_ms, ms);
    }}
    CG_CK(cudaMemcpy(hOut.data(), dC, hOut.size() * 4, cudaMemcpyDeviceToHost));
'''
        body = load_bench_tmpl("bench_gemm.cu.tmpl", "planar_imma_mxint8", P0=launch_part)
        if split_active:
            common_top = "#include <limits>\n" + common_top
    elif quant == "mxfp6_e2m3_planar":
        body = load_bench_tmpl("bench_gemm.cu.tmpl", "planar_imma_q4_1", P0=kname, P1=kname)
    elif quant == "mxint8_planar":
        body = load_bench_tmpl("bench_gemm.cu.tmpl", "planar_imma_q2_0", P0=kname, P1=kname)
    elif quant == "q4_1_planar":
        body = load_bench_tmpl("bench_gemm.cu.tmpl", "planar_imma_nf4", P0=kname, P1=kname)
    elif quant == "q2_0_planar":
        body = load_bench_tmpl("bench_gemm.cu.tmpl", "planar_imma_common_tail", P0=kname, P1=kname)
    else:  # nf4_planar
        body = load_bench_tmpl("bench_gemm.cu.tmpl", "planar_imma_extra_a", P0=kname, P1=kname)
    foot = load_bench_tmpl("bench_gemm.cu.tmpl", "planar_imma_extra_b", P0=quant, P1=quant)
    return common_top + body + foot


def _bench_ext_gemv(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    q = str(plan["quant"])
    threads = int(cand["threads"])
    rpw = int(cand["rows_per_warp"])
    rows_cta = (threads // 32) * rpw
    n_def = int(plan.get("n_dim") or 256)
    k_def = int(plan.get("k_dim") or 1024)
    _ka, b_bytes, b_el, _bc = EXT_GEMV_SPECS[q]
    head = load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_ext_block", P0=n_def, P1=k_def, P2=rows_cta - 1, P3=rows_cta, P4=threads)
    if q == "bf16_pass":
        body = rf'''
    const int rb = K * 2;
    std::vector<uint8_t> hW(static_cast<size_t>(N) * rb + 16u, 0u);
    for (int r = 0; r < N; ++r) for (int k = 0; k < K; ++k) {{
        uint16_t b = static_cast<uint16_t>(0x3C00u + (splitmix64(rng) & 0x03FFu));
        if (splitmix64(rng) & 1u) b |= 0x8000u;
        std::memcpy(hW.data() + static_cast<size_t>(r) * rb + k * 2, &b, 2);
        ref[r] += static_cast<double>(host_bf16_f32(b)) * static_cast<double>(hXf[k]);
    }}
    uint8_t* dW = nullptr; CG_CK(cudaMalloc(&dW, hW.size())); CG_CK(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice));
    for (int i = 0; i < iters; ++i) {{ CG_CK(cudaEventRecord(e0)); {kname}<<<grid, block>>>(dW, dXf, dY, N, K, rb); CG_CK(cudaEventRecord(e1)); CG_CK(cudaEventSynchronize(e1)); float ms=0; CG_CK(cudaEventElapsedTime(&ms,e0,e1)); best_ms=std::fmin(best_ms,ms); }}
    CG_CK(cudaMemcpy(hOut.data(), dY, N * 4, cudaMemcpyDeviceToHost));
    CG_CK(cudaFree(dW));
'''
    elif q in ("fp8_e4m3_row", "fp8_e4m3fnuz_row"):
        is_fnuz = "1" if q == "fp8_e4m3fnuz_row" else "0"
        body = load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_ext_fp8_row", P0=is_fnuz, P1=is_fnuz, P2=kname)
    elif q in ("exl3_half_mcg", "exl3_half_mul1"):
        two_k = 7 if q == "exl3_half_mcg" else 5
        is_mcg = "1" if q == "exl3_half_mcg" else "0"
        body = load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_ext_exl3_half", P0=two_k, P1=is_mcg, P2=kname)
    elif q in ("prog23_q2", "prog23_q3"):
        use_q3 = "1" if q == "prog23_q3" else "0"
        body = load_bench_tmpl("bench_gemv.cu.tmpl", "gemv_ext_prog23", P0=use_q3, P1=kname)
    else:
        fill_block_code = {
            "q4_1": r'''
        uint16_t db = f32_to_f16_bits(0.05f + 0.01f * (splitmix64(rng) & 7u));
        uint16_t mb = f32_to_f16_bits(-0.2f + 0.05f * (splitmix64(rng) & 7u));
        std::memcpy(bp, &db, 2); std::memcpy(bp + 2, &mb, 2);
        double df = f16_to_f32_host(db), mf = f16_to_f32_host(mb);
        for (int j = 0; j < 16; ++j) {
            uint8_t q0 = splitmix64(rng) & 15u, q1 = splitmix64(rng) & 15u;
            bp[4 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
            s += (df * q0 + mf) * hXi[b * 32 + j] + (df * q1 + mf) * hXi[b * 32 + 16 + j];
        }''',
            "q5_0": r'''
        uint16_t db = f32_to_f16_bits(0.05f + 0.01f * (splitmix64(rng) & 7u));
        uint32_t qh = static_cast<uint32_t>(splitmix64(rng));
        std::memcpy(bp, &db, 2); std::memcpy(bp + 2, &qh, 4);
        double df = f16_to_f32_host(db);
        for (int j = 0; j < 16; ++j) {
            uint8_t l0 = splitmix64(rng) & 15u, l1 = splitmix64(rng) & 15u;
            bp[6 + j] = static_cast<uint8_t>(l0 | (l1 << 4));
            int q0 = static_cast<int>(l0 | (((qh >> j) & 1u) << 4)) - 16;
            int q1 = static_cast<int>(l1 | (((qh >> (j + 16)) & 1u) << 4)) - 16;
            s += df * (q0 * hXi[b * 32 + j] + q1 * hXi[b * 32 + 16 + j]);
        }''',
            "q5_1": r'''
        uint16_t db = f32_to_f16_bits(0.05f + 0.01f * (splitmix64(rng) & 7u));
        uint16_t mb = f32_to_f16_bits(-0.2f + 0.05f * (splitmix64(rng) & 7u));
        uint32_t qh = static_cast<uint32_t>(splitmix64(rng));
        std::memcpy(bp, &db, 2); std::memcpy(bp + 2, &mb, 2); std::memcpy(bp + 4, &qh, 4);
        double df = f16_to_f32_host(db), mf = f16_to_f32_host(mb);
        for (int j = 0; j < 16; ++j) {
            uint8_t l0 = splitmix64(rng) & 15u, l1 = splitmix64(rng) & 15u;
            bp[8 + j] = static_cast<uint8_t>(l0 | (l1 << 4));
            int q0 = static_cast<int>(l0 | (((qh >> j) & 1u) << 4));
            int q1 = static_cast<int>(l1 | (((qh >> (j + 16)) & 1u) << 4));
            s += (df * q0 + mf) * hXi[b * 32 + j] + (df * q1 + mf) * hXi[b * 32 + 16 + j];
        }''',
            "q6_0": r'''
        uint16_t db = f32_to_f16_bits(0.04f + 0.01f * (splitmix64(rng) & 7u));
        std::memcpy(bp, &db, 2);
        uint32_t qh0 = static_cast<uint32_t>(splitmix64(rng)), qh1 = static_cast<uint32_t>(splitmix64(rng));
        std::memcpy(bp + 2, &qh0, 4); std::memcpy(bp + 6, &qh1, 4);
        double df = f16_to_f32_host(db);
        for (int e = 0; e < 8; ++e) {
            int i = e & 3;
            uint32_t hw = ((i & 1) ? qh1 : qh0) >> ((i < 2) ? 0u : 4u);
            for (int c = 0; c < 4; ++c) {
                uint8_t nib = static_cast<uint8_t>(splitmix64(rng) & 15u);
                if (e < 4) bp[10 + i * 4 + c] |= nib; else bp[10 + i * 4 + c] |= static_cast<uint8_t>(nib << 4);
                uint32_t hb = (e < 4) ? (((hw >> (c * 8)) & 3u) << 4) : ((((hw >> (c * 8)) >> 2) & 3u) << 4);
                int qv = static_cast<int>(nib | hb) - 32;
                s += df * qv * hXi[b * 32 + e * 4 + c];
            }
        }''',
            "q8_1": r'''
        uint16_t db = f32_to_f16_bits(0.05f + 0.01f * (splitmix64(rng) & 7u));
        std::memcpy(bp, &db, 2);
        double df = f16_to_f32_host(db);
        for (int j = 0; j < 32; ++j) { int8_t q = static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 63u) - 31); bp[4 + j] = static_cast<uint8_t>(q); s += df * q * hXi[b * 32 + j]; }''',
            "q8_k": r'''
        float df = 0.02f + 0.005f * (splitmix64(rng) & 7u);
        std::memcpy(bp, &df, 4);
        for (int j = 0; j < 256; ++j) { int8_t q = static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 63u) - 31); bp[8 + j] = static_cast<uint8_t>(q); s += static_cast<double>(df) * q * hXi[b * 256 + j]; }''',
            "q8_k64": r'''
        float df = 0.02f + 0.005f * (splitmix64(rng) & 7u);
        std::memcpy(bp, &df, 4);
        for (int j = 0; j < 64; ++j) { int8_t q = static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 63u) - 31); bp[4 + j] = static_cast<uint8_t>(q); s += static_cast<double>(df) * q * hXi[b * 64 + j]; }''',
            "q8_k128": r'''
        float df = 0.02f + 0.005f * (splitmix64(rng) & 7u);
        std::memcpy(bp, &df, 4);
        for (int j = 0; j < 128; ++j) { int8_t q = static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 63u) - 31); bp[16 + j] = static_cast<uint8_t>(q); s += static_cast<double>(df) * q * hXi[b * 128 + j]; }''',
            "q2_0": r'''
        uint16_t db = f32_to_f16_bits(0.1f + 0.02f * (splitmix64(rng) & 7u));
        std::memcpy(bp, &db, 2);
        double df = f16_to_f32_host(db);
        for (int j = 0; j < 64; ++j) { uint8_t q = splitmix64(rng) & 3u; bp[2 + (j >> 2)] |= static_cast<uint8_t>(q << ((j & 3) * 2)); s += df * (static_cast<int>(q) - 1) * hXi[b * 64 + j]; }''',
            "pq1_0": r'''
        uint16_t db = f32_to_f16_bits(0.1f + 0.02f * (splitmix64(rng) & 7u));
        std::memcpy(bp, &db, 2);
        double df = f16_to_f32_host(db);
        for (int j = 0; j < 64; ++j) { uint8_t q = splitmix64(rng) & 1u; bp[2 + (j >> 3)] |= static_cast<uint8_t>(q << (j & 7)); s += df * (q ? 1 : -1) * hXi[b * 64 + j]; }''',
            "pq2_0": r'''
        uint16_t db = f32_to_f16_bits(0.1f + 0.02f * (splitmix64(rng) & 7u));
        std::memcpy(bp, &db, 2);
        double df = f16_to_f32_host(db);
        for (int j = 0; j < 128; ++j) { uint8_t q = splitmix64(rng) & 3u; bp[2 + (j >> 2)] |= static_cast<uint8_t>(q << ((j & 3) * 2)); s += df * (static_cast<int>(q) - 1) * hXi[b * 128 + j]; }''',
            "pq2_0m": r'''
        uint16_t db = f32_to_f16_bits(0.1f + 0.02f * (splitmix64(rng) & 7u));
        uint16_t mb = f32_to_f16_bits(-0.15f + 0.04f * (splitmix64(rng) & 7u));
        std::memcpy(bp, &db, 2); std::memcpy(bp + 2, &mb, 2);
        double df = f16_to_f32_host(db), mf = f16_to_f32_host(mb);
        for (int j = 0; j < 128; ++j) { uint8_t q = splitmix64(rng) & 3u; bp[4 + (j >> 2)] |= static_cast<uint8_t>(q << ((j & 3) * 2)); s += (df * q + mf) * hXi[b * 128 + j]; }''',
            "mxfp6_e2m3": r'''
        uint8_t eb = static_cast<uint8_t>(124u + (splitmix64(rng) & 7u)); bp[0] = eb;
        double df = e8m0_to_f32_host(eb) * 0.125;
        for (int j = 0; j < 32; ++j) {
            uint32_t c = splitmix64(rng) & 0x3Fu; int bit = j * 6;
            bp[1 + (bit >> 3)] |= static_cast<uint8_t>((c << (bit & 7)) & 0xFFu);
            if ((bit & 7) > 2) bp[2 + (bit >> 3)] |= static_cast<uint8_t>(c >> (8 - (bit & 7)));
            s += df * host_e2m3_x8(c) * hXi[b * 32 + j];
        }''',
            "mxfp6_e3m2": r'''
        uint8_t eb = static_cast<uint8_t>(124u + (splitmix64(rng) & 7u)); bp[0] = eb;
        double df = e8m0_to_f32_host(eb) * 0.0625;
        for (int j = 0; j < 32; ++j) {
            uint32_t c = splitmix64(rng) & 0x3Fu; int bit = j * 6;
            bp[1 + (bit >> 3)] |= static_cast<uint8_t>((c << (bit & 7)) & 0xFFu);
            if ((bit & 7) > 2) bp[2 + (bit >> 3)] |= static_cast<uint8_t>(c >> (8 - (bit & 7)));
            s += df * host_e3m2_x16(c) * hXi[b * 32 + j];
        }''',
            "mxint8": r'''
        uint8_t eb = static_cast<uint8_t>(124u + (splitmix64(rng) & 7u)); bp[0] = eb;
        double df = e8m0_to_f32_host(eb);
        for (int j = 0; j < 32; ++j) { int8_t q = static_cast<int8_t>(static_cast<int>(splitmix64(rng) % 127u) - 63); bp[1 + j] = static_cast<uint8_t>(q); s += df * q * hXi[b * 32 + j]; }''',
            "nf4": r'''
        uint16_t db = f32_to_f16_bits(0.1f + 0.02f * (splitmix64(rng) & 7u));
        std::memcpy(bp, &db, 2);
        double df = f16_to_f32_host(db) * (1.0 / 127.0);
        for (int j = 0; j < 32; ++j) {
            uint8_t q0 = splitmix64(rng) & 15u, q1 = splitmix64(rng) & 15u;
            bp[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
            s += df * HOST_NF4_TBL[q0] * hXi[b * 64 + (j / 4) * 4 + (j & 3)] + df * HOST_NF4_TBL[q1] * hXi[b * 64 + 4 + (j / 4) * 4 + (j & 3)];
        }''',
            "awq_u4_zp_g128": r'''
        uint16_t db = f32_to_f16_bits(0.05f + 0.01f * (splitmix64(rng) & 7u));
        uint8_t zp = splitmix64(rng) & 15u;
        std::memcpy(bp, &db, 2); bp[2] = zp; bp[3] = 0u;
        double df = f16_to_f32_host(db);
        for (int j = 0; j < 64; ++j) {
            uint8_t q0 = splitmix64(rng) & 15u, q1 = splitmix64(rng) & 15u;
            bp[4 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
            s += df * ((static_cast<int>(q0) - zp) * hXi[b * 128 + j] + (static_cast<int>(q1) - zp) * hXi[b * 128 + 64 + j]);
        }''',
            "int3_g128": r'''
        uint16_t db = f32_to_f16_bits(0.05f + 0.01f * (splitmix64(rng) & 7u));
        uint8_t zp = splitmix64(rng) & 7u;
        std::memcpy(bp, &db, 2); bp[2] = zp; bp[3] = 0u;
        double df = f16_to_f32_host(db);
        for (int j = 0; j < 128; ++j) {
            uint32_t q = splitmix64(rng) & 7u; int bit = j * 3;
            bp[4 + (bit >> 3)] |= static_cast<uint8_t>((q << (bit & 7)) & 0xFFu);
            if ((bit & 7) > 5) bp[5 + (bit >> 3)] |= static_cast<uint8_t>(q >> (8 - (bit & 7)));
            s += df * (static_cast<int>(q) - zp) * hXi[b * 128 + j];
        }''',
            "sushi_e2m2": r'''
        uint32_t e2m2 = static_cast<uint32_t>(splitmix64(rng) & 15u);
        uint32_t inv = static_cast<uint32_t>((splitmix64(rng) & 1u) << 11u);
        uint32_t meta = e2m2 | inv;
        std::memcpy(bp + 96, &meta, 4);
        double sc = static_cast<double>(HOST_E2M2_MAG[e2m2 & 7u]) * ((e2m2 & 8u) ? -0.5 : 0.5) * (inv ? -1.0 : 1.0);
        for (int i = 0; i < 16; ++i) {
            uint8_t h0 = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
            uint8_t h1 = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
            bp[64 + i * 2] = h0; bp[64 + i * 2 + 1] = h1;
            for (int c = 0; c < 4; ++c) {
                uint8_t l0 = splitmix64(rng) & 15u, l1 = splitmix64(rng) & 15u;
                bp[i * 4 + c] = static_cast<uint8_t>(l0 | (l1 << 4));
                int q0 = static_cast<int>(l0 | (((h0 >> (c * 2)) & 3u) << 4)) - 32;
                int q1 = static_cast<int>(l1 | (((h1 >> (c * 2)) & 3u) << 4)) - 32;
                s += sc * (q0 * hXi[b * 128 + i * 4 + c] + q1 * hXi[b * 128 + 64 + i * 4 + c]);
            }
        }''',
        }[q]
        if q == "nf4":
            # Fix lane packing order matching gemv_ext_nf4_impl: e=0..15, w = byte[e*2..e*2+3], lo=(e%2==0), hi=(e%2==1)
            fill_block_code = r'''
        uint16_t db = f32_to_f16_bits(0.1f + 0.02f * (splitmix64(rng) & 7u));
        std::memcpy(bp, &db, 2);
        double df = f16_to_f32_host(db) * (1.0 / 127.0);
        for (int j = 0; j < 32; ++j) {
            uint8_t q0 = splitmix64(rng) & 15u, q1 = splitmix64(rng) & 15u;
            bp[2 + j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
        for (int e = 0; e < 16; ++e) {
            for (int c = 0; c < 4; ++c) {
                uint8_t byte_v = bp[2 + (e >> 1) * 4 + c];
                uint8_t q = (e & 1) ? ((byte_v >> 4) & 15u) : (byte_v & 15u);
                s += df * HOST_NF4_TBL[q] * hXi[b * 64 + e * 4 + c];
            }
        }'''
        body = rf'''
    const int nb = K / {b_el};
    const int rb = nb * {b_bytes};
    std::vector<uint8_t> hW(static_cast<size_t>(N) * rb + 16u, 0u);
    for (int r = 0; r < N; ++r) {{
        double s = 0.0;
        for (int b = 0; b < nb; ++b) {{
            uint8_t* bp = hW.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * {b_bytes};
            {fill_block_code}
        }}
        ref[r] = s * static_cast<double>(x_sc);
    }}
    uint8_t* dW = nullptr; CG_CK(cudaMalloc(&dW, hW.size())); CG_CK(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice));
    float* dXsc = nullptr; CG_CK(cudaMalloc(&dXsc, 4)); CG_CK(cudaMemcpy(dXsc, &x_sc, 4, cudaMemcpyHostToDevice));
    for (int i = 0; i < iters; ++i) {{ CG_CK(cudaEventRecord(e0)); {kname}<<<grid, block>>>(dW, dXi, dXsc, dY, N, K, rb); CG_CK(cudaEventRecord(e1)); CG_CK(cudaEventSynchronize(e1)); float ms=0; CG_CK(cudaEventElapsedTime(&ms,e0,e1)); best_ms=std::fmin(best_ms,ms); }}
    CG_CK(cudaMemcpy(hOut.data(), dY, N * 4, cudaMemcpyDeviceToHost));
    CG_CK(cudaFree(dXsc)); CG_CK(cudaFree(dW));
'''
    foot = rf'''
    if (plant_fault && !hOut.empty()) {{
        float fault_ref = 1.0f;
        for (float v : hOut) fault_ref = std::fmax(fault_ref, std::fabs(v));
        hOut[0] += fault_ref * 0.5f + 1.0f;
    }}
    double max_err = 0.0, max_ref = 1e-6;
    for (int r = 0; r < N; ++r) {{
        if (!std::isfinite(hOut[r])) {{ std::fprintf(stderr, "PARITY: FAIL non-finite @%d\n", r); return plant_fault ? 2 : 1; }}
        max_err = std::fmax(max_err, std::fabs(static_cast<double>(hOut[r]) - ref[r]));
        max_ref = std::fmax(max_ref, std::fabs(ref[r]));
    }}
    double rel = max_err / max_ref;
    if (!std::isfinite(rel) || rel > 1e-5) {{
        std::fprintf(stderr, "PARITY: FAIL {q} rel=%.6e\n", rel);
        return plant_fault ? 2 : 1;
    }}
    std::printf("PARITY: PASS {q} rel=%.3e best_ms=%.4f\n", rel, best_ms);
    CG_CK(cudaFree(dXi)); CG_CK(cudaFree(dXf)); CG_CK(cudaFree(dY));
    return 0;
}}
'''
    return head + body + foot


def _bench_ext_repack(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    mode = str(plan["quant"])
    threads = int(cand["threads"])
    n_def = int(plan.get("n_dim") or 64)
    k_def = int(plan.get("k_dim") or 512)
    head = rf'''
int main(int argc, char** argv) {{
    int N = {n_def}, K = {k_def}, iters = 10;
    bool plant_fault = false;
    for (int i = 1; i < argc; ++i) {{
        if ((!std::strcmp(argv[i], "--n") || !std::strcmp(argv[i], "--N")) && i + 1 < argc) N = std::atoi(argv[++i]);
        else if ((!std::strcmp(argv[i], "--k") || !std::strcmp(argv[i], "--K")) && i + 1 < argc) K = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--plant-fault")) plant_fault = true;
    }}
    uint64_t rng = 0x55AA112233445566ULL;
    cudaEvent_t e0, e1; CG_CK(cudaEventCreate(&e0)); CG_CK(cudaEventCreate(&e1));
    float best_ms = 1e30f;
'''
    if mode in ("q4_0_r8", "q2_x8_block"):
        sh = 5 if mode == "q4_0_r8" else 6
        body = load_bench_tmpl("bench_repack_quant.cu.tmpl", "repack_ext", P0=sh, P1=threads - 1, P2=threads, P3=threads, P4=kname, P5=mode, P6=mode, P7=mode)
    elif mode in ("planar_u4_p1", "planar_u4_p2", "planar_u4_p3", "planar_u4_p4"):
        planes = int(mode[-1])
        body = rf'''
    const int k_steps = K / 64;
    std::vector<uint4> hSrc(static_cast<size_t>(N) * k_steps * {planes}), hDst(static_cast<size_t>(N) * k_steps * {planes});
    for (auto& v : hSrc) {{ v.x = splitmix64(rng); v.y = splitmix64(rng); v.z = splitmix64(rng); v.w = splitmix64(rng); }}
    uint4 *dSrc = nullptr, *dDst = nullptr;
    CG_CK(cudaMalloc(&dSrc, hSrc.size() * 16)); CG_CK(cudaMalloc(&dDst, hDst.size() * 16));
    CG_CK(cudaMemcpy(dSrc, hSrc.data(), hSrc.size() * 16, cudaMemcpyHostToDevice));
    dim3 grid((N * k_steps + {threads - 1}) / {threads}), block({threads});
    for (int i = 0; i < iters; ++i) {{ CG_CK(cudaEventRecord(e0)); {kname}<<<grid, block>>>(dSrc, dDst, N, k_steps); CG_CK(cudaEventRecord(e1)); CG_CK(cudaEventSynchronize(e1)); float ms=0; CG_CK(cudaEventElapsedTime(&ms,e0,e1)); best_ms=std::fmin(best_ms,ms); }}
    CG_CK(cudaMemcpy(hDst.data(), dDst, hDst.size() * 16, cudaMemcpyDeviceToHost));
    if (plant_fault) hDst[0].x ^= 1u;
    for (int n = 0; n < N; ++n) for (int st = 0; st < k_steps; ++st) for (int p = 0; p < {planes}; ++p) {{
        uint4 a = hSrc[(static_cast<size_t>(n) * k_steps + st) * {planes} + p];
        uint4 b = hDst[(static_cast<size_t>(st) * {planes} + p) * N + n];
        if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) {{ std::fprintf(stderr, "PARITY: FAIL {mode}\n"); return plant_fault ? 2 : 1; }}
    }}
    std::printf("PARITY: PASS exact bit-for-bit {mode} best_ms=%.4f\n", best_ms);
    CG_CK(cudaFree(dSrc)); CG_CK(cudaFree(dDst));
    return 0;
}}
'''
    else:
        elem_t = "uint8_t" if mode == "planar_scales_u8" else "uint16_t"
        div = 32 if mode == "planar_scales_u8" else 64
        eb = 1 if mode == "planar_scales_u8" else 2
        body = rf'''
    const int n_grp = std::max(1, K / {div});
    std::vector<{elem_t}> hSrc(static_cast<size_t>(N) * n_grp), hDst(static_cast<size_t>(N) * n_grp);
    for (auto& v : hSrc) v = static_cast<{elem_t}>(splitmix64(rng));
    {elem_t} *dSrc = nullptr, *dDst = nullptr;
    CG_CK(cudaMalloc(&dSrc, hSrc.size() * {eb})); CG_CK(cudaMalloc(&dDst, hDst.size() * {eb}));
    CG_CK(cudaMemcpy(dSrc, hSrc.data(), hSrc.size() * {eb}, cudaMemcpyHostToDevice));
    dim3 grid((n_grp + 31) / 32, (N + 31) / 32), block({threads});
    for (int i = 0; i < iters; ++i) {{ CG_CK(cudaEventRecord(e0)); {kname}<<<grid, block>>>(dSrc, dDst, N, n_grp); CG_CK(cudaEventRecord(e1)); CG_CK(cudaEventSynchronize(e1)); float ms=0; CG_CK(cudaEventElapsedTime(&ms,e0,e1)); best_ms=std::fmin(best_ms,ms); }}
    CG_CK(cudaMemcpy(hDst.data(), dDst, hDst.size() * {eb}, cudaMemcpyDeviceToHost));
    if (plant_fault) hDst[0] ^= 1u;
    for (int n = 0; n < N; ++n) for (int g = 0; g < n_grp; ++g) {{
        if (hSrc[static_cast<size_t>(n) * n_grp + g] != hDst[static_cast<size_t>(g) * N + n]) {{ std::fprintf(stderr, "PARITY: FAIL {mode}\n"); return plant_fault ? 2 : 1; }}
    }}
    std::printf("PARITY: PASS exact bit-for-bit {mode} best_ms=%.4f\n", best_ms);
    CG_CK(cudaFree(dSrc)); CG_CK(cudaFree(dDst));
    return 0;
}}
'''
    return head + body
