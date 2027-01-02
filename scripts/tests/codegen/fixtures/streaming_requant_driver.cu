
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "tca_bf16_sec.cuh"

#define CK(c) do { cudaError_t e_ = (c); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERR %s:%d (%s): %s\n", __FILE__, __LINE__, #c, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

struct RepackPol128 { static constexpr int kThreads = 128; };
struct RequantPass1Stats { uint32_t global_amax_bits, pad0; uint64_t total_blocks, four_over_six_wins; };
struct RequantStatsAccum {
    double sum_sq_ref, sum_sq_q, sum_dot, sum_sq_err, hessian_err;
    double sum_dot_half_cross, sum_sq_ref_lo, sum_sq_ref_hi;
    double sum_d1, sum_d2, sum_d3, sum_d4;
    uint64_t total_elems, count_broken_gt1, tail_overflow;
    uint32_t max_abs_err_bits, tail_count, hist_bins[256];
};
struct Fitq2EncCfg { int fam, vec, bits_l, ksc, wc, wf, fb, sc, dl, c256; float unit; int max_c; };

extern "C" {
__global__ void k_r2b_dequant_fp8_e4m3_b128(const uint8_t*, const void*, const void*, const uint32_t*, float4*, int, int, int);
__global__ void k_r2b_ldlq_hessian_prep(double*, double*, int*, double*, double, int);
__global__ void k_r2b_ldlq_chol_inv(const double*, const double*, double*, double*, double*, int*, double*, double, double, int, int);
__global__ void k_r2b_ldlq_step_tile16(const float*, float*, float*, const double*, const double*, const double*, const float*, float, int, int, int);
__global__ void k_svd_sketch_y_slab(const float*, const float*, double*, int, int, int);
__global__ void k_svd_sketch_g_slab(const float*, const double*, double*, int, int, int);
__global__ void k_svd_finalize_v(const double*, double*, double*, double*, double*, double*, int, int, int);
__global__ void k_svd_compute_u_slab(const float*, const double*, double*, int, int, int);
__global__ void k_svd_subtract_res_slab(const float*, const double*, const double*, float*, int, int, int);
__global__ void k_quant_trellis_fitq2_encode(const float*, const float*, int, int, Fitq2EncCfg, float*, uint32_t*, uint32_t*, uint16_t*, int, uint32_t*, float*, int*);
__global__ void k_quant_trellis_ols_row_scale(const float*, const float*, const float*, float*, int, int, float);
__global__ void k_basis_fwht128_wrap(const float*, const float*, float*, int, int, int, int);
__global__ void k_stats_p1_wrap(const float*, float*, RequantPass1Stats*, int, int, int);
__global__ void k_stats_ev_wrap(const float*, const float*, const float*, const float*, RequantStatsAccum*, float*, unsigned int, float, int, int, int);
void launch_enc_nvfp4(const float*, uint32_t*, float, int, uint32_t*, int, int, int, cudaStream_t);
void launch_enc_shq(const float*, uint32_t*, float*, float, int, int, int, int, int, cudaStream_t);
void launch_enc_int4_g128(const float*, uint32_t*, float*, float*, int, int, int, int, int, cudaStream_t);
}

extern "C" __global__ __launch_bounds__(128) void k_tca_bf16_encode(
    const uint32_t* __restrict__ s, uint32_t* __restrict__ d, const uint32_t* __restrict__ o, uint32_t* __restrict__ w, int nb) {
    repack_tca_tbe_bf16_encode_impl<RepackPol128>(s, d, o, w, nb);
}
extern "C" __global__ __launch_bounds__(128) void k_tca_bf16_decode(
    const uint32_t* __restrict__ s, const uint32_t* __restrict__ o, uint32_t* __restrict__ d, int nb) {
    repack_tca_tbe_bf16_decode_impl<RepackPol128>(s, o, d, nb);
}

__device__ __forceinline__ float d_e2m1_to_f32(uint32_t nib) {
    const float tbl[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = tbl[nib & 7u];
    return (nib & 8u) ? -v : v;
}
__device__ __forceinline__ float d_ue4m3_to_f32(uint32_t b) {
    const uint32_t c = b & 0x7Fu;
    if (c == 0x7Fu) return 0.0f;
    const uint32_t e = (c >> 3u) & 0xFu, m = c & 7u;
    return (e == 0u) ? ldexpf(static_cast<float>(m), -9) : ldexpf(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
}
__global__ void k_dequant_nvfp4_blk64(const uint32_t* __restrict__ src, const float* __restrict__ rc, float t_sc, int mir,
                                      float* __restrict__ dst, int ro, int sr, int kc) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= sr) return;
    const int ng = kc >> 6;
    const uint32_t* rp = src + static_cast<size_t>(ro + r) * ng * 9u;
    float* op = dst + static_cast<size_t>(r) * kc;
    const float ca = rc ? rc[ro + r] : 0.0f;
    for (int b = static_cast<int>(threadIdx.x); b < ng; b += static_cast<int>(blockDim.x)) {
        const uint32_t* bp = rp + static_cast<size_t>(b) * 9u;
        const uint32_t dw = bp[0];
        for (int s = 0; s < 4; ++s) {
            const uint32_t db = (dw >> static_cast<uint32_t>(s * 8)) & 0xFFu;
            const float sc = d_ue4m3_to_f32(db & 0x7Fu) * t_sc;
            const float cs = (mir && (db & 0x80u)) ? -ca : ca;
            const uint32_t w0 = bp[1 + s * 2], w1 = bp[2 + s * 2];
            for (int i = 0; i < 8; ++i) {
                const uint32_t b8 = ((i < 4) ? w0 : w1) >> static_cast<uint32_t>((i & 3) * 8);
                op[b * 64 + s * 16 + i] = d_e2m1_to_f32(b8 & 0xFu) * sc + cs;
                op[b * 64 + s * 16 + 8 + i] = d_e2m1_to_f32((b8 >> 4u) & 0xFu) * sc + cs;
            }
        }
    }
}
__global__ void k_dequant_int4_g128_sym(const uint32_t* __restrict__ src, const float* __restrict__ sc_f,
                                        float* __restrict__ dst, int ro, int sr, int kc) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= sr) return;
    const int ng = kc >> 7;
    const uint8_t* rp = reinterpret_cast<const uint8_t*>(src + static_cast<size_t>(ro + r) * ng * 16u);
    const float* sp = sc_f + static_cast<size_t>(ro + r) * ng;
    float* op = dst + static_cast<size_t>(r) * kc;
    for (int i = static_cast<int>(threadIdx.x); i < kc / 2; i += static_cast<int>(blockDim.x)) {
        const int b32 = i >> 4, j = i & 15;
        const uint8_t bv = rp[b32 * 16 + j];
        const float sc = sp[b32 >> 2];
        op[b32 * 32 + j] = static_cast<float>(static_cast<int>(bv & 0xFu) - 8) * sc;
        op[b32 * 32 + 16 + j] = static_cast<float>(static_cast<int>((bv >> 4u) & 0xFu) - 8) * sc;
    }
}
__global__ void k_tile_16x16(const float* __restrict__ src, const float* __restrict__ rs, float* __restrict__ dst, int nr, int kc, int inv_pack) {
    const int n_tk = kc >> 4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(nr) * kc) return;
    const int r = static_cast<int>(idx / kc), c = static_cast<int>(idx % kc);
    const size_t tidx = (static_cast<size_t>((r >> 4) * n_tk + (c >> 4)) << 8u) + static_cast<size_t>((r & 15) * 16 + (c & 15));
    if (inv_pack == 0) {
        const float s = (rs && rs[r] > 0.0f) ? (1.0f / rs[r]) : 1.0f;
        dst[tidx] = src[idx] * s;
    } else {
        dst[idx] = src[tidx] * (rs ? rs[r] : 1.0f);
    }
}
__global__ void k_f32_to_f16(const float* __restrict__ s, uint16_t* __restrict__ d, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __half_as_ushort(__float2half_rn(s[i]));
}
__global__ void k_expand_rs(const float* __restrict__ rs, float* __restrict__ gs, int nr, int ng) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < nr * ng) gs[i] = rs[i / ng];
}
__global__ void k_flip_one_bit(uint32_t* b, size_t idx) { if (threadIdx.x == 0 && blockIdx.x == 0) b[idx] ^= 1u; }

template <typename T> static T* dalloc(size_t n, bool zero = false) {
    T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); if (zero) CK(cudaMemset(p, 0, n * sizeof(T))); return p;
}
template <typename T> static T* hpin(size_t n) { T* p = nullptr; CK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocDefault)); return p; }
static void rd_bin(const std::string& path, void* dst, size_t nb) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f || std::fread(dst, 1, nb, f) != nb) { std::fprintf(stderr, "read fail: %s\n", path.c_str()); std::exit(3); }
    std::fclose(f);
}
static void wr_bin(const std::string& path, const void* src, size_t nb) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(src, 1, nb, f) != nb) { std::fprintf(stderr, "write fail: %s\n", path.c_str()); std::exit(3); }
    std::fclose(f);
}
template <typename T> static T* dload(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}
template <typename T> static void ddump(const std::string& path, const T* dp, size_t n) {
    std::vector<T> h(n); CK(cudaMemcpy(h.data(), dp, n * sizeof(T), cudaMemcpyDeviceToHost)); wr_bin(path, h.data(), n * sizeof(T));
}
static uint64_t sm64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL; uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31);
}
static float f32_gauss(uint64_t& s) {
    float a = 0.0f; for (int i = 0; i < 6; ++i) a += (static_cast<float>(sm64(s) & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
    return a * 0.70710678f;
}
static uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = 0u; std::memcpy(&u, &v, 4); return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
static void print_stats_json(const char* lbl, const RequantStatsAccum& a) {
    float me = 0.0f; std::memcpy(&me, &a.max_abs_err_bits, 4);
    std::printf("\"%s\":{\"sum_sq_ref\":%.17g,\"sum_sq_q\":%.17g,\"sum_dot\":%.17g,\"sum_sq_err\":%.17g,\"hessian_err\":%.17g,"
                "\"sum_dot_half_cross\":%.17g,\"sum_sq_ref_lo\":%.17g,\"sum_sq_ref_hi\":%.17g,"
                "\"sum_d1\":%.17g,\"sum_d2\":%.17g,\"sum_d3\":%.17g,\"sum_d4\":%.17g,\"max_abs_err\":%.17g,"
                "\"total_elems\":%llu,\"count_broken_gt1\":%llu,\"tail_count\":%u,\"tail_overflow\":%llu,\"hist_bins\":[",
                lbl, a.sum_sq_ref, a.sum_sq_q, a.sum_dot, a.sum_sq_err, a.hessian_err,
                a.sum_dot_half_cross, a.sum_sq_ref_lo, a.sum_sq_ref_hi, a.sum_d1, a.sum_d2, a.sum_d3, a.sum_d4, static_cast<double>(me),
                static_cast<unsigned long long>(a.total_elems), static_cast<unsigned long long>(a.count_broken_gt1),
                a.tail_count, static_cast<unsigned long long>(a.tail_overflow));
    for (int i = 0; i < 256; ++i) std::printf("%s%u", (i ? "," : ""), a.hist_bins[i]);
    std::printf("]}");
}
static double run_stats(cudaStream_t st, const float* dr, const float* dq, const float* dd, const float* dt,
                        int nr, int kc, int sr, RequantStatsAccum& out) {
    auto* da = dalloc<RequantStatsAccum>(1, true);
    const uint32_t tc = 262144u; auto* df = dalloc<float>(tc);
    for (int s = 0; s < nr / sr; ++s) {
        const int ro = s * sr;
        k_stats_ev_wrap<<<sr, 128, 0, st>>>(dr + static_cast<size_t>(ro) * kc, dq + static_cast<size_t>(ro) * kc, dd, dt, da, df, tc, 0.0f, ro, sr, kc);
    }
    CK(cudaMemcpyAsync(&out, da, sizeof(out), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    cudaFree(da); cudaFree(df);
    return (out.sum_sq_err > 0.0) ? (10.0 * std::log10(out.sum_sq_ref / out.sum_sq_err)) : 99.0;
}

static int cmd_stream_big(int n_rows, int k_cols, int slab_rows, int corrupt_bit) {
    const int n_slabs = n_rows / slab_rows, q_dim = 36, rank = 32;
    const size_t total = static_cast<size_t>(n_rows) * k_cols, se = static_cast<size_t>(slab_rows) * k_cols;
    const size_t bw = se / 2u, nv4w = static_cast<size_t>(slab_rows) * (k_cols / 64) * 9u;
    const int bblk = static_cast<int>(se / 128u);

    float *hw[2], *hr[2], *dw[2], *dr[2], *dq[2]; uint32_t *hb[2], *hd[2], *db[2], *dbe[2], *dbd[2], *dbw[2]; double *dy[2], *du[2];
    for (int i = 0; i < 2; ++i) {
        hw[i] = hpin<float>(se); hr[i] = hpin<float>(se); hb[i] = hpin<uint32_t>(bw); hd[i] = hpin<uint32_t>(bw);
        dw[i] = dalloc<float>(se); dr[i] = dalloc<float>(se); dq[i] = dalloc<float>(se);
        db[i] = dalloc<uint32_t>(bw); dbe[i] = dalloc<uint32_t>(static_cast<size_t>(bblk) * 65u);
        dbd[i] = dalloc<uint32_t>(bw); dbw[i] = dalloc<uint32_t>(bblk);
        dy[i] = dalloc<double>(static_cast<size_t>(slab_rows) * q_dim); du[i] = dalloc<double>(static_cast<size_t>(slab_rows) * rank);
    }
    std::vector<float> h_om(static_cast<size_t>(k_cols) * q_dim), h_dg(k_cols), h_tr(n_rows, 0.25f);
    std::vector<float> h_ut(static_cast<size_t>(n_rows) * 8u), h_vt(static_cast<size_t>(k_cols) * 8u);
    uint64_t rng = 0x517CC1B727220A95ULL;
    for (auto& x : h_om) x = f32_gauss(rng) * 0.1f;
    for (auto& x : h_ut) x = f32_gauss(rng) * 0.4f;
    for (auto& x : h_vt) x = f32_gauss(rng) * 0.4f;
    for (int c = 0; c < k_cols; ++c) h_dg[c] = 0.5f + 0.05f * static_cast<float>(c & 15);
    auto* d_om = dload(h_om); auto* d_dg = dload(h_dg); auto* d_tr = dload(h_tr);
    auto* d_g = dalloc<double>(static_cast<size_t>(k_cols) * q_dim, true);
    auto* d_qb = dalloc<double>(static_cast<size_t>(k_cols) * q_dim); auto* d_rb = dalloc<double>(static_cast<size_t>(q_dim) * q_dim);
    auto* d_sy = dalloc<double>(static_cast<size_t>(q_dim) * q_dim); auto* d_ev = dalloc<double>(static_cast<size_t>(q_dim) * q_dim);
    auto* d_v = dalloc<double>(static_cast<size_t>(k_cols) * rank);
    auto* d_n66 = dalloc<uint32_t>(static_cast<size_t>(n_slabs) * nv4w);
    auto* d_n46 = dalloc<uint32_t>(static_cast<size_t>(n_slabs) * nv4w);
    auto* d_shq = dalloc<uint32_t>(static_cast<size_t>(n_slabs) * nv4w);
    auto* d_win = dalloc<uint32_t>(1, true); auto* d_rc = dalloc<float>(n_rows);
    auto* d_tmp = dalloc<float>(65536); auto* d_ramax = dalloc<float>(n_rows);
    auto* d_p1 = dalloc<RequantPass1Stats>(1, true);
    auto *d_a66 = dalloc<RequantStatsAccum>(1, true), *d_a46 = dalloc<RequantStatsAccum>(1, true), *d_ash = dalloc<RequantStatsAccum>(1, true);

    auto fill_slab = [&](int s, float* wo, uint32_t* bo) {
        const int r0 = s * slab_rows;
        uint64_t sr = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(s + 1) * 0xBF58476D1CE4E5B9ULL);
        for (int rl = 0; rl < slab_rows; ++rl) {
            const float rb = (((r0 + rl) & 1) == 0) ? 0.42f : -0.38f;
            const float* ur = &h_ut[static_cast<size_t>(r0 + rl) * 8u];
            for (int c = 0; c < k_cols; ++c) {
                const float* vr = &h_vt[static_cast<size_t>(c) * 8u];
                float lr = 0.0f; for (int t = 0; t < 8; ++t) lr += ur[t] * vr[t];
                const float val = lr + f32_gauss(sr) * 0.18f + rb + (((c & 63) == 13) ? 1.6f : 0.0f);
                wo[static_cast<size_t>(rl) * k_cols + c] = val;
                const float av = std::fabs(val);
                const float qe = (av < 0.25f) ? 0.125f : ((av < 0.5f) ? 0.375f : ((av < 1.0f) ? 0.75f : 1.5f));
                const uint16_t h16 = f32_to_bf16_rn((val >= 0.0f ? 1.0f : -1.0f) * qe * (1.0f + static_cast<float>(sr & 127u) / 256.0f));
                const size_t wi = static_cast<size_t>(rl) * (k_cols / 2) + (c >> 1);
                bo[wi] = ((c & 1) == 0) ? static_cast<uint32_t>(h16) : (bo[wi] | (static_cast<uint32_t>(h16) << 16u));
            }
        }
    };

    cudaStream_t st_io = nullptr, st_ex = nullptr;
    CK(cudaStreamCreateWithFlags(&st_io, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&st_ex, cudaStreamNonBlocking));
    cudaEvent_t ev_h[2], ev_d[2];
    for (int i = 0; i < 2; ++i) { CK(cudaEventCreateWithFlags(&ev_h[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_d[i], cudaEventDisableTiming)); }

    uint64_t flips = 0u, raw_w = static_cast<uint64_t>(n_slabs) * bw, enc_w = 0u;
    double w_n2 = 0.0, res_n2 = 0.0;
    uint32_t ref_n4[64] = {}, ref_sh[64] = {};
    std::vector<uint32_t> hwt(bblk);
    const float t_sc = 0.5f;
    dim3 gdy((q_dim + 127) / 128, slab_rows), gdg((q_dim + 127) / 128, k_cols);

    auto harvest_bf16 = [&](int slot) {
        CK(cudaEventSynchronize(ev_d[slot]));
        for (size_t i = 0; i < bw; ++i) if (hb[slot][i] != hd[slot][i]) flips += 1u;
        CK(cudaMemcpy(hwt.data(), dbw[slot], hwt.size() * 4u, cudaMemcpyDeviceToHost));
        for (uint32_t x : hwt) enc_w += x;
    };
    for (int s = 0; s < n_slabs; ++s) {
        const int sl = s & 1;
        if (s >= 2) harvest_bf16(sl);
        fill_slab(s, hw[sl], hb[sl]);
        for (size_t i = 0; i < se; ++i) w_n2 += static_cast<double>(hw[sl][i]) * hw[sl][i];
        CK(cudaMemcpyAsync(dw[sl], hw[sl], se * 4u, cudaMemcpyHostToDevice, st_io));
        CK(cudaMemcpyAsync(db[sl], hb[sl], bw * 4u, cudaMemcpyHostToDevice, st_io));
        CK(cudaEventRecord(ev_h[sl], st_io));
        CK(cudaStreamWaitEvent(st_ex, ev_h[sl], 0));
        const int g_tca = (bblk + 3) / 4, ro = s * slab_rows;
        k_tca_bf16_encode<<<g_tca, 128, 0, st_ex>>>(db[sl], dbe[sl], nullptr, dbw[sl], bblk);
        if (corrupt_bit && s == 0) k_flip_one_bit<<<1, 1, 0, st_ex>>>(dbe[sl], 10u);
        k_tca_bf16_decode<<<g_tca, 128, 0, st_ex>>>(dbe[sl], nullptr, dbd[sl], bblk);
        k_svd_sketch_y_slab<<<gdy, 128, 0, st_ex>>>(dw[sl], d_om, dy[sl], slab_rows, k_cols, q_dim);
        k_svd_sketch_g_slab<<<gdg, 128, 0, st_ex>>>(dw[sl], dy[sl], d_g, slab_rows, k_cols, q_dim);
        k_stats_p1_wrap<<<slab_rows, 128, 0, st_ex>>>(dw[sl], d_ramax, d_p1, ro, slab_rows, k_cols);
        launch_enc_nvfp4(dw[sl], d_n66, t_sc, 0, nullptr, ro, slab_rows, k_cols, st_ex);
        k_dequant_nvfp4_blk64<<<slab_rows, 128, 0, st_ex>>>(d_n66, nullptr, t_sc, 0, dq[sl], ro, slab_rows, k_cols);
        k_stats_ev_wrap<<<slab_rows, 128, 0, st_ex>>>(dw[sl], dq[sl], d_dg, d_tr, d_a66, d_tmp, 65536u, 0.0f, ro, slab_rows, k_cols);
        launch_enc_nvfp4(dw[sl], d_n46, t_sc, 1, d_win, ro, slab_rows, k_cols, st_ex);
        k_dequant_nvfp4_blk64<<<slab_rows, 128, 0, st_ex>>>(d_n46, nullptr, t_sc, 0, dq[sl], ro, slab_rows, k_cols);
        k_stats_ev_wrap<<<slab_rows, 128, 0, st_ex>>>(dw[sl], dq[sl], d_dg, d_tr, d_a46, d_tmp, 65536u, 0.0f, ro, slab_rows, k_cols);
        launch_enc_shq(dw[sl], d_shq, d_rc, t_sc, 1, 1, ro, slab_rows, k_cols, st_ex);
        k_dequant_nvfp4_blk64<<<slab_rows, 128, 0, st_ex>>>(d_shq, d_rc, t_sc, 1, dq[sl], ro, slab_rows, k_cols);
        k_stats_ev_wrap<<<slab_rows, 128, 0, st_ex>>>(dw[sl], dq[sl], d_dg, d_tr, d_ash, d_tmp, 65536u, 0.0f, ro, slab_rows, k_cols);
        if (s == 0) {
            CK(cudaMemcpyAsync(ref_n4, d_n46, sizeof(ref_n4), cudaMemcpyDeviceToHost, st_ex));
            CK(cudaMemcpyAsync(ref_sh, d_shq, sizeof(ref_sh), cudaMemcpyDeviceToHost, st_ex));
        }
        CK(cudaMemcpyAsync(hd[sl], dbd[sl], bw * 4u, cudaMemcpyDeviceToHost, st_ex));
        CK(cudaEventRecord(ev_d[sl], st_ex));
    }
    for (int t = 0; t < ((n_slabs < 2) ? n_slabs : 2); ++t) harvest_bf16((n_slabs - 1 - t) & 1);
    k_svd_finalize_v<<<1, 64, 0, st_ex>>>(d_g, d_qb, d_rb, d_sy, d_ev, d_v, k_cols, q_dim, rank);
    CK(cudaStreamSynchronize(st_ex));

    dim3 gdu((rank + 127) / 128, slab_rows), gds((k_cols + 127) / 128, slab_rows);
    for (int s = 0; s < n_slabs; ++s) {
        const int sl = s & 1;
        if (s >= 2) { CK(cudaEventSynchronize(ev_d[sl])); for (size_t i = 0; i < se; ++i) res_n2 += static_cast<double>(hr[sl][i]) * hr[sl][i]; }
        fill_slab(s, hw[sl], hb[sl]);
        CK(cudaMemcpyAsync(dw[sl], hw[sl], se * 4u, cudaMemcpyHostToDevice, st_io));
        CK(cudaEventRecord(ev_h[sl], st_io)); CK(cudaStreamWaitEvent(st_ex, ev_h[sl], 0));
        k_svd_compute_u_slab<<<gdu, 128, 0, st_ex>>>(dw[sl], d_v, du[sl], slab_rows, k_cols, rank);
        k_svd_subtract_res_slab<<<gds, 128, 0, st_ex>>>(dw[sl], du[sl], d_v, dr[sl], slab_rows, k_cols, rank);
        CK(cudaMemcpyAsync(hr[sl], dr[sl], se * 4u, cudaMemcpyDeviceToHost, st_ex));
        CK(cudaEventRecord(ev_d[sl], st_ex));
    }
    for (int t = 0; t < ((n_slabs < 2) ? n_slabs : 2); ++t) {
        const int sl = (n_slabs - 1 - t) & 1; CK(cudaEventSynchronize(ev_d[sl]));
        for (size_t i = 0; i < se; ++i) res_n2 += static_cast<double>(hr[sl][i]) * hr[sl][i];
    }

    uint32_t wins = 0u; RequantPass1Stats p1{}; RequantStatsAccum a66{}, a46{}, ash{};
    CK(cudaMemcpy(&wins, d_win, 4u, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&p1, d_p1, sizeof(p1), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&a66, d_a66, sizeof(a66), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&a46, d_a46, sizeof(a46), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ash, d_ash, sizeof(ash), cudaMemcpyDeviceToHost));
    float gamax = 0.0f; std::memcpy(&gamax, &p1.global_amax_bits, 4);

    // 1-slab vs multi-slab bit-exact check for NVFP4 4/6 & SHq & SVD G
    fill_slab(0, hw[0], hb[0]); CK(cudaMemcpy(dw[0], hw[0], se * 4u, cudaMemcpyHostToDevice));
    auto *cn4 = dalloc<uint32_t>(nv4w), *csh = dalloc<uint32_t>(nv4w); auto* crc = dalloc<float>(slab_rows);
    launch_enc_nvfp4(dw[0], cn4, t_sc, 1, nullptr, 0, slab_rows, k_cols, nullptr);
    launch_enc_shq(dw[0], csh, crc, t_sc, 1, 1, 0, slab_rows, k_cols, nullptr);
    CK(cudaDeviceSynchronize());
    uint32_t hn4[64] = {}, hsh[64] = {}; CK(cudaMemcpy(hn4, cn4, sizeof(hn4), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hsh, csh, sizeof(hsh), cudaMemcpyDeviceToHost));
    int n4d = 0, shd = 0; for (int i = 0; i < 64; ++i) { n4d += (hn4[i] != ref_n4[i]); shd += (hsh[i] != ref_sh[i]); }
    cudaFree(cn4); cudaFree(csh); cudaFree(crc);

    const int cr = (n_slabs >= 2) ? (2 * slab_rows) : slab_rows;
    auto* dwc = dalloc<float>(static_cast<size_t>(cr) * k_cols); auto* dyc = dalloc<double>(static_cast<size_t>(cr) * q_dim);
    auto *dg1 = dalloc<double>(static_cast<size_t>(k_cols) * q_dim, true), *dg2 = dalloc<double>(static_cast<size_t>(k_cols) * q_dim, true);
    for (int s = 0; s < cr / slab_rows; ++s) { fill_slab(s, hw[0], hb[0]); CK(cudaMemcpy(dwc + static_cast<size_t>(s) * se, hw[0], se * 4u, cudaMemcpyHostToDevice)); }
    dim3 gdy1((q_dim + 127) / 128, cr);
    k_svd_sketch_y_slab<<<gdy1, 128>>>(dwc, d_om, dyc, cr, k_cols, q_dim); k_svd_sketch_g_slab<<<gdg, 128>>>(dwc, dyc, dg1, cr, k_cols, q_dim);
    for (int s = 0; s < cr / slab_rows; ++s) {
        const float* ws = dwc + static_cast<size_t>(s) * se;
        k_svd_sketch_y_slab<<<gdy, 128>>>(ws, d_om, dy[0], slab_rows, k_cols, q_dim); k_svd_sketch_g_slab<<<gdg, 128>>>(ws, dy[0], dg2, slab_rows, k_cols, q_dim);
    }
    CK(cudaDeviceSynchronize());
    std::vector<double> g1(static_cast<size_t>(k_cols) * q_dim), g2(static_cast<size_t>(k_cols) * q_dim);
    CK(cudaMemcpy(g1.data(), dg1, g1.size() * 8u, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(g2.data(), dg2, g2.size() * 8u, cudaMemcpyDeviceToHost));
    double gdiff = 0.0; for (size_t i = 0; i < g1.size(); ++i) gdiff = std::max(gdiff, std::fabs(g1[i] - g2[i]));
    cudaFree(dwc); cudaFree(dyc); cudaFree(dg1); cudaFree(dg2);

    std::printf("{\"n_rows\":%d,\"k_cols\":%d,\"slab_rows\":%d,\"n_slabs\":%d,\"total_elems\":%llu,"
                "\"bf16_bit_flips\":%llu,\"bf16_raw_words\":%llu,\"bf16_enc_words\":%llu,\"bf16_ratio\":%.6f,"
                "\"svd_w_norm2\":%.12g,\"svd_res_norm2\":%.12g,\"svd_g_max_diff\":%.12e,"
                "\"nv4_4over6_wins\":%u,\"nv4_slab_diff\":%d,\"shq_slab_diff\":%d,\"global_amax\":%.6f,",
                n_rows, k_cols, slab_rows, n_slabs, static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(flips), static_cast<unsigned long long>(raw_w), static_cast<unsigned long long>(enc_w),
                raw_w ? static_cast<double>(enc_w) / static_cast<double>(raw_w) : 1.0,
                w_n2, res_n2, gdiff, wins, n4d, shd, static_cast<double>(gamax));
    print_stats_json("stats_nv4_66", a66); std::printf(","); print_stats_json("stats_nv4_46", a46);
    std::printf(","); print_stats_json("stats_shq_46", ash); std::printf("}\n");

    for (int i = 0; i < 2; ++i) {
        cudaFreeHost(hw[i]); cudaFreeHost(hr[i]); cudaFreeHost(hb[i]); cudaFreeHost(hd[i]);
        cudaFree(dw[i]); cudaFree(dr[i]); cudaFree(dq[i]); cudaFree(db[i]); cudaFree(dbe[i]); cudaFree(dbd[i]); cudaFree(dbw[i]);
        cudaFree(dy[i]); cudaFree(du[i]); cudaEventDestroy(ev_h[i]); cudaEventDestroy(ev_d[i]);
    }
    cudaFree(d_om); cudaFree(d_dg); cudaFree(d_tr); cudaFree(d_g); cudaFree(d_qb); cudaFree(d_rb); cudaFree(d_sy); cudaFree(d_ev); cudaFree(d_v);
    cudaFree(d_n66); cudaFree(d_n46); cudaFree(d_shq); cudaFree(d_win); cudaFree(d_rc); cudaFree(d_tmp); cudaFree(d_ramax);
    cudaFree(d_p1); cudaFree(d_a66); cudaFree(d_a46); cudaFree(d_ash); cudaStreamDestroy(st_io); cudaStreamDestroy(st_ex);
    return 0;
}

static int cmd_fp8_ldlq_int4(const char* out_dir, int n_rows, int k_cols, int slab_rows) {
    const int n_slabs = n_rows / slab_rows, ng = k_cols / 128;
    const size_t wc = static_cast<size_t>(n_rows) * k_cols, kk = static_cast<size_t>(k_cols) * k_cols;
    std::string dir(out_dir);
    std::vector<uint8_t> hf(wc); std::vector<float> hfs(static_cast<size_t>(n_rows) * ng), hrs(n_rows), hdg(k_cols), htr(n_rows, 0.25f);
    std::vector<double> hH(kk), hdx(kk);
    rd_bin(dir + "/fp8_w.bin", hf.data(), hf.size()); rd_bin(dir + "/fp8_sc.bin", hfs.data(), hfs.size() * 4u);
    rd_bin(dir + "/H_fp64.bin", hH.data(), hH.size() * 8u); rd_bin(dir + "/dxxt_fp64.bin", hdx.data(), hdx.size() * 8u);
    rd_bin(dir + "/int4_row_sc.bin", hrs.data(), hrs.size() * 4u);
    for (int c = 0; c < k_cols; ++c) hdg[c] = static_cast<float>(hH[static_cast<size_t>(c) * k_cols + c]);

    auto* d_fp8 = dload(hf); auto* d_fsc = dload(hfs); auto* d_H = dload(hH); auto* d_dx = dload(hdx);
    auto* d_rs = dload(hrs); auto* d_dg = dload(hdg); auto* d_tr = dload(htr);
    auto *d_wd = dalloc<float>(wc), *d_ww = dalloc<float>(wc), *d_ql = dalloc<float>(wc);
    auto *d_qr32 = dalloc<float>(wc), *d_ql32 = dalloc<float>(wc);
    auto *d_gs = dalloc<float>(static_cast<size_t>(n_rows) * ng), *d_rts = dalloc<float>(static_cast<size_t>(n_rows) * ng);
    auto *d_i4l = dalloc<uint32_t>(static_cast<size_t>(n_rows) * ng * 16u), *d_i4r = dalloc<uint32_t>(static_cast<size_t>(n_rows) * ng * 16u);
    auto *d_ws16 = dalloc<uint16_t>(static_cast<size_t>(n_rows) * ng), *d_rsc16 = dalloc<uint16_t>(n_rows);
    auto *d_wl = dalloc<double>(kk), *d_U = dalloc<double>(kk), *d_P = dalloc<double>(kk), *d_md = dalloc<double>(1), *d_ud = dalloc<double>(1);
    auto *d_dead = dalloc<int>(k_cols), *d_st = dalloc<int>(1);
    cudaStream_t st = nullptr; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    for (int s = 0; s < n_slabs; ++s) {
        const int ro = s * slab_rows;
        k_r2b_dequant_fp8_e4m3_b128<<<slab_rows, 128, 0, st>>>(d_fp8, d_fsc, nullptr, nullptr, reinterpret_cast<float4*>(d_wd + static_cast<size_t>(ro) * k_cols), ro, slab_rows, k_cols);
    }
    CK(cudaMemcpyAsync(d_ww, d_wd, wc * 4u, cudaMemcpyDeviceToDevice, st));
    k_r2b_ldlq_hessian_prep<<<1, 128, 0, st>>>(d_H, d_dx, d_dead, d_md, 0.05, k_cols);
    k_r2b_ldlq_chol_inv<<<1, 128, 0, st>>>(d_H, d_dx, d_wl, d_U, d_P, d_st, d_ud, 0.05, 0.25, 0, k_cols);
    const int g_step = (slab_rows + 7) / 8;
    for (int s = 0; s < n_slabs; ++s) {
        const int ro = s * slab_rows;
        k_r2b_ldlq_step_tile16<<<g_step, 128, 0, st>>>(d_wd + static_cast<size_t>(ro) * k_cols, d_ww + static_cast<size_t>(ro) * k_cols,
            d_ql + static_cast<size_t>(ro) * k_cols, d_U, d_P, nullptr, d_rs + ro, 0.20f, 0, slab_rows, k_cols);
    }
    k_expand_rs<<<(n_rows * ng + 127) / 128, 128, 0, st>>>(d_rs, d_gs, n_rows, ng);
    CK(cudaMemcpyAsync(d_rts, d_gs, static_cast<size_t>(n_rows) * ng * 4u, cudaMemcpyDeviceToDevice, st));
    for (int s = 0; s < n_slabs; ++s) {
        const int ro = s * slab_rows;
        launch_enc_int4_g128(d_ql + static_cast<size_t>(ro) * k_cols, d_i4l, d_gs, nullptr, 0, 1, ro, slab_rows, k_cols, st);
        k_dequant_int4_g128_sym<<<slab_rows, 128, 0, st>>>(d_i4l, d_gs, d_ql32 + static_cast<size_t>(ro) * k_cols, ro, slab_rows, k_cols);
        launch_enc_int4_g128(d_wd + static_cast<size_t>(ro) * k_cols, d_i4r, d_rts, nullptr, 0, 1, ro, slab_rows, k_cols, st);
        k_dequant_int4_g128_sym<<<slab_rows, 128, 0, st>>>(d_i4r, d_rts, d_qr32 + static_cast<size_t>(ro) * k_cols, ro, slab_rows, k_cols);
    }
    k_f32_to_f16<<<(static_cast<size_t>(n_rows) * ng + 127) / 128, 128, 0, st>>>(d_gs, d_ws16, static_cast<size_t>(n_rows) * ng);
    std::vector<float> h_ones(n_rows, 1.0f); auto* d_ones = dload(h_ones);
    k_f32_to_f16<<<(n_rows + 127) / 128, 128, 0, st>>>(d_ones, d_rsc16, n_rows);
    CK(cudaStreamSynchronize(st));

    RequantStatsAccum al{}, ar{};
    const double sq_l = run_stats(st, d_wd, d_ql32, d_dg, d_tr, n_rows, k_cols, slab_rows, al);
    const double sq_r = run_stats(st, d_wd, d_qr32, d_dg, d_tr, n_rows, k_cols, slab_rows, ar);
    int cs = -1; CK(cudaMemcpy(&cs, d_st, 4u, cudaMemcpyDeviceToHost));
    ddump(dir + "/int4_w_bytes.bin", reinterpret_cast<const uint8_t*>(d_i4l), static_cast<size_t>(n_rows) * ng * 64u);
    ddump(dir + "/int4_ws_f16.bin", d_ws16, static_cast<size_t>(n_rows) * ng);
    ddump(dir + "/int4_rsc_f16.bin", d_rsc16, n_rows);
    ddump(dir + "/w_fp8_deq.bin", d_wd, wc); ddump(dir + "/w_ldlq_f32.bin", d_ql32, wc); ddump(dir + "/w_rtn_f32.bin", d_qr32, wc);
    std::printf("{\"chol_status\":%d,\"sqnr_ldlq\":%.6f,\"sqnr_rtn\":%.6f,", cs, sq_l, sq_r);
    print_stats_json("stats_ldlq", al); std::printf(","); print_stats_json("stats_rtn", ar); std::printf("}\n");

    cudaFree(d_fp8); cudaFree(d_fsc); cudaFree(d_H); cudaFree(d_dx); cudaFree(d_rs); cudaFree(d_dg); cudaFree(d_tr);
    cudaFree(d_wd); cudaFree(d_ww); cudaFree(d_ql); cudaFree(d_qr32); cudaFree(d_ql32); cudaFree(d_gs); cudaFree(d_rts);
    cudaFree(d_i4l); cudaFree(d_i4r); cudaFree(d_ws16); cudaFree(d_rsc16); cudaFree(d_wl); cudaFree(d_U); cudaFree(d_P);
    cudaFree(d_md); cudaFree(d_ud); cudaFree(d_dead); cudaFree(d_st); cudaFree(d_ones); cudaStreamDestroy(st);
    return 0;
}

static int cmd_fwht_fitq2_ols(const char* out_dir, int n_rows, int k_cols, int slab_rows, const char* tag, int k_beam,
                              int fam, int vec, int bits_l, int ksc, int wc, int wf, int fb, int sc, int dl, int c256, float unit, int max_c) {
    const int n_slabs = n_rows / slab_rows, nt = (n_rows / 16) * (k_cols / 16), tw = wc + wf, nst = 256 / vec;
    const int cs = (ksc >= 10) ? (k_beam * 16) : (k_beam << ksc);
    const size_t wcnt = static_cast<size_t>(n_rows) * k_cols, kk = static_cast<size_t>(k_cols) * k_cols;
    std::string dir(out_dir), pfx = dir + "/" + tag;
    std::vector<float> hw(wcnt), hsg(k_cols), hrs(n_rows), hdg(k_cols), htr(n_rows, 0.25f), hdm(wcnt);
    rd_bin(dir + "/fitq2_w_in.bin", hw.data(), wcnt * 4u); rd_bin(dir + "/fwht_signs.bin", hsg.data(), k_cols * 4u);
    rd_bin(dir + "/fitq2_init_rs.bin", hrs.data(), n_rows * 4u); rd_bin(dir + "/fitq2_diag.bin", hdg.data(), k_cols * 4u);
    for (int r = 0; r < n_rows; ++r) std::memcpy(&hdm[static_cast<size_t>(r) * k_cols], hdg.data(), static_cast<size_t>(k_cols) * 4u);
    std::vector<double> hhr(kk, 0.0);
    for (int c = 0; c < k_cols; ++c) hhr[static_cast<size_t>(c) * k_cols + c] = static_cast<double>(hdg[c]);

    auto* d_wi = dload(hw); auto* d_sg = dload(hsg); auto* d_irs = dload(hrs); auto* d_dg = dload(hdg);
    auto* d_tr = dload(htr); auto* d_dm = dload(hdm); auto* d_hr = dload(hhr);
    auto *d_wr = dalloc<float>(wcnt), *d_wrec = dalloc<float>(wcnt), *d_ors = dalloc<float>(n_rows);
    auto *d_ti = dalloc<float>(wcnt), *d_tq = dalloc<float>(wcnt), *d_tw = dalloc<float>(wcnt);
    auto *d_qu = dalloc<float>(wcnt), *d_qi = dalloc<float>(wcnt), *d_qo = dalloc<float>(wcnt), *d_gc = dalloc<float>(static_cast<size_t>(nt) * cs);
    auto *d_gt = dalloc<uint32_t>(static_cast<size_t>(nt) * cs), *d_gl = dalloc<uint32_t>(static_cast<size_t>(nt) * nst * k_beam);
    auto *d_ot = dalloc<uint32_t>(static_cast<size_t>(nt) * tw); auto* d_gp = dalloc<uint16_t>(static_cast<size_t>(nt) * nst * k_beam);
    auto *d_mc = dalloc<int>(1, true), *d_hd = dalloc<int>(k_cols), *d_hs = dalloc<int>(1);
    auto *d_hm = dalloc<double>(1), *d_hu = dalloc<double>(kk), *d_hwl = dalloc<double>(kk), *d_hud = dalloc<double>(1);
    cudaStream_t st = nullptr; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    for (int s = 0; s < n_slabs; ++s) {
        const int ro = s * slab_rows;
        k_basis_fwht128_wrap<<<slab_rows, 128, 0, st>>>(d_wi + static_cast<size_t>(ro) * k_cols, d_sg, d_wr + static_cast<size_t>(ro) * k_cols, ro, slab_rows, k_cols, 0);
        k_basis_fwht128_wrap<<<slab_rows, 128, 0, st>>>(d_wr + static_cast<size_t>(ro) * k_cols, d_sg, d_wrec + static_cast<size_t>(ro) * k_cols, ro, slab_rows, k_cols, 1);
    }
    k_r2b_ldlq_hessian_prep<<<1, 128, 0, st>>>(d_hr, nullptr, d_hd, d_hm, 0.05, k_cols);
    k_r2b_ldlq_chol_inv<<<1, 128, 0, st>>>(d_hr, nullptr, d_hwl, d_hu, nullptr, d_hs, d_hud, 0.05, 0.0, 1, k_cols);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_wr, d_irs, d_ti, n_rows, k_cols, 0);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_dm, nullptr, d_tw, n_rows, k_cols, 0);
    Fitq2EncCfg cfg{fam, vec, bits_l, ksc, wc, wf, fb, sc, dl, c256, unit, max_c};
    k_quant_trellis_fitq2_encode<<<nt, 256, 0, st>>>(d_ti, d_tw, nt, k_beam, cfg, d_gc, d_gt, d_gl, d_gp, cs, d_ot, d_tq, d_mc);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_tq, nullptr, d_qu, n_rows, k_cols, 1);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_tq, d_irs, d_qi, n_rows, k_cols, 1);
    k_quant_trellis_ols_row_scale<<<(n_rows + 3) / 4, 128, 0, st>>>(d_wr, d_qu, d_dg, d_ors, n_rows, k_cols, 1.0f);
    k_tile_16x16<<<(wcnt + 255) / 256, 256, 0, st>>>(d_tq, d_ors, d_qo, n_rows, k_cols, 1);
    CK(cudaStreamSynchronize(st));

    RequantStatsAccum ai{}, ao{};
    const double sq_i = run_stats(st, d_wr, d_qi, d_dg, d_tr, n_rows, k_cols, slab_rows, ai);
    const double sq_o = run_stats(st, d_wr, d_qo, d_dg, d_tr, n_rows, k_cols, slab_rows, ao);
    std::vector<float> hrec(wcnt); CK(cudaMemcpy(hrec.data(), d_wrec, wcnt * 4u, cudaMemcpyDeviceToHost));
    double fe = 0.0; for (size_t i = 0; i < wcnt; ++i) fe = std::max(fe, std::fabs(static_cast<double>(hrec[i]) - hw[i]));
    ddump(pfx + "_tiles.bin", d_ot, static_cast<size_t>(nt) * tw); ddump(pfx + "_ols_rs.bin", d_ors, n_rows);
    ddump(pfx + "_q_rot_f32.bin", d_qo, wcnt); ddump(pfx + "_w_rot_f32.bin", d_wr, wcnt);
    std::printf("{\"tag\":\"%s\",\"fwht_inv_err\":%.12e,\"sqnr_init\":%.6f,\"sqnr_ols\":%.6f,", tag, fe, sq_i, sq_o);
    print_stats_json("stats_init", ai); std::printf(","); print_stats_json("stats_ols", ao); std::printf("}\n");

    cudaFree(d_wi); cudaFree(d_sg); cudaFree(d_irs); cudaFree(d_dg); cudaFree(d_tr); cudaFree(d_dm); cudaFree(d_hr);
    cudaFree(d_wr); cudaFree(d_wrec); cudaFree(d_ors); cudaFree(d_ti); cudaFree(d_tq); cudaFree(d_tw);
    cudaFree(d_qu); cudaFree(d_qi); cudaFree(d_qo); cudaFree(d_gc); cudaFree(d_gt); cudaFree(d_gl); cudaFree(d_ot);
    cudaFree(d_gp); cudaFree(d_mc); cudaFree(d_hd); cudaFree(d_hs); cudaFree(d_hm); cudaFree(d_hu); cudaFree(d_hwl); cudaFree(d_hud);
    cudaStreamDestroy(st);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 5;
    if (std::strcmp(argv[1], "stream_big") == 0) return cmd_stream_big(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]));
    if (std::strcmp(argv[1], "fp8_ldlq_int4") == 0) return cmd_fp8_ldlq_int4(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]));
    if (std::strcmp(argv[1], "fwht_fitq2_ols") == 0) {
        return cmd_fwht_fitq2_ols(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]), argv[6], std::atoi(argv[7]),
            std::atoi(argv[8]), std::atoi(argv[9]), std::atoi(argv[10]), std::atoi(argv[11]), std::atoi(argv[12]), std::atoi(argv[13]),
            std::atoi(argv[14]), std::atoi(argv[15]), std::atoi(argv[16]), std::atoi(argv[17]), static_cast<float>(std::atof(argv[18])), std::atoi(argv[19]));
    }
    return 6;
}
