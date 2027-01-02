#pragma once
// Portable vision and multimodal kernels (zero arch-conditional guards, zero FP16/BF16 intermediates, zero ATOM/RED):
//   - vision_patch_embed_conv_impl: variable-resolution Conv2D/Conv3D patchify driven by grid_thw + cu_seqlens.
//   - vision_mrope_2d_impl: 2D/3D multimodal rotary position embedding reusing pure-FP32 double-float exp2 + CW sincos.
//   - vision_spatial_merge_impl: spatial (merge_h x merge_w) pixel/token shuffle preserving ragged grid_thw order.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin vision_grid_helpers
__device__ __forceinline__ bool vision_load_grid_hw(
    const int32_t* __restrict__ grid_thw, int img_id, int& gh, int& gw
) {
    gh = grid_thw[img_id * 3 + 1];
    gw = grid_thw[img_id * 3 + 2];
    return (gh > 0 && gw > 0);
}
// @section:end vision_grid_helpers

// @section:begin vision_patch_embed
template <int kTileM>
__device__ __forceinline__ void vision_accum_shfl_row(
    float4 (&acc)[kTileM], float p_src, int ks, const float4& w
) {
#pragma unroll
    for (int mi = 0; mi < kTileM; ++mi) {
        const float px = __shfl_sync(0xFFFFFFFFu, p_src, ks * kTileM + mi);
        acc[mi].x = fmaf(px, w.x, acc[mi].x);
        acc[mi].y = fmaf(px, w.y, acc[mi].y);
        acc[mi].z = fmaf(px, w.z, acc[mi].z);
        acc[mi].w = fmaf(px, w.w, acc[mi].w);
    }
}

__device__ __forceinline__ void vision_step_shfl_row_fast(
    float4 (&acc)[8], float p_cur, int ks, int d_out4,
    const float4*& w_ptr, float4& w_cur
) {
    w_ptr += d_out4;
    const float4 w_nxt = *w_ptr;
    vision_accum_shfl_row(acc, p_cur, ks, w_cur);
    w_cur = w_nxt;
}

__device__ __forceinline__ void vision_step_shfl_row(
    float4 (&acc)[8], float p_cur, int ks, int kn, int k_vol,
    int d_out4, const float4*& w_ptr, float4& w_cur
) {
    float4 w_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (kn < k_vol) {
        w_ptr += d_out4;
        w_nxt = *w_ptr;
    }
    vision_accum_shfl_row(acc, p_cur, ks, w_cur);
    w_cur = w_nxt;
}

__device__ __forceinline__ uint64_t vision_img_pixel_base(
    const int32_t* __restrict__ grid_thw, int img_id, int lane,
    int p_t, int p_h, int p_w, int c_in
) {
    uint64_t img_base = 0u;
    const uint64_t p_vol = static_cast<uint64_t>(p_t) * static_cast<uint64_t>(p_h)
        * static_cast<uint64_t>(p_w) * static_cast<uint64_t>(c_in);
    for (int j = lane; j < img_id; j += 32) {
        img_base += static_cast<uint64_t>(grid_thw[j * 3 + 0])
                  * static_cast<uint64_t>(grid_thw[j * 3 + 1])
                  * static_cast<uint64_t>(grid_thw[j * 3 + 2]) * p_vol;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        img_base += __shfl_xor_sync(0xFFFFFFFFu, img_base, off);
    }
    return img_base;
}

__device__ __forceinline__ void vision_store_vec4_tile(
    float* __restrict__ out_tokens, int tok0, int img_toks, int d_out,
    int m_base, int oc4_idx, bool valid, const float4 (&acc)[8]
) {
    if (!valid) {
        return;
    }
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        const int p_out = m_base + mi;
        if (p_out < img_toks) {
            const size_t out_row = static_cast<size_t>(tok0 + p_out) * static_cast<size_t>(d_out);
            *reinterpret_cast<float4*>(out_tokens + out_row + static_cast<size_t>(oc4_idx)) = acc[mi];
        }
    }
}

__device__ __forceinline__ size_t vision_patch_pix_off_coords(
    int t, int h, int w, int c, int h_full, int w_full, int c_in
) {
    return ((static_cast<size_t>(t) * static_cast<size_t>(h_full) + static_cast<size_t>(h))
            * static_cast<size_t>(w_full) + static_cast<size_t>(w)) * static_cast<size_t>(c_in)
        + static_cast<size_t>(c);
}

__device__ __forceinline__ void vision_patch_pix_coords(
    int lin, int thw_vol, int hw_vol, int p_w, int& c, int& dt, int& dh, int& dw
) {
    c = div_pos_i32(lin, thw_vol);
    const int rem_t = lin - c * thw_vol;
    dt = div_pos_i32(rem_t, hw_vol);
    const int rem_h = rem_t - dt * hw_vol;
    dh = div_pos_i32(rem_h, p_w);
    dw = rem_h - dh * p_w;
}

__device__ __forceinline__ size_t vision_patch_pix_off(
    int lin, int thw_vol, int hw_vol, int p_w,
    int t_st, int h_st, int w_st, int h_full, int w_full, int c_in
) {
    int c = 0;
    int dt = 0;
    int dh = 0;
    int dw = 0;
    vision_patch_pix_coords(lin, thw_vol, hw_vol, p_w, c, dt, dh, dw);
    return vision_patch_pix_off_coords(t_st + dt, h_st + dh, w_st + dw, c, h_full, w_full, c_in);
}

__device__ __forceinline__ const float* vision_step_pix_ptr(
    const float* base_pix, const float* pix_ptr,
    int k_nxt, int k_vol, int k_step, bool p_ld_ok,
    int p_ld, int gh, int gw, int p_t, int p_h, int p_w, int c_in,
    int& c_ld, int& dt_ld, int& dh_ld, int& dw_ld
) {
    if (!p_ld_ok || k_nxt >= k_vol) {
        return pix_ptr;
    }
    if (p_w >= k_step) {
        dw_ld += k_step;
        if (dw_ld >= p_w) {
            dw_ld -= p_w;
            if (++dh_ld >= p_h) {
                dh_ld = 0;
                if (++dt_ld >= p_t) {
                    dt_ld = 0;
                    ++c_ld;
                }
            }
            const int tmp_ld = div_pos_i32(p_ld, gw);
            const int w_g_ld = p_ld - tmp_ld * gw;
            const int t_g_ld = div_pos_i32(tmp_ld, gh);
            const int h_g_ld = tmp_ld - t_g_ld * gh;
            return base_pix + vision_patch_pix_off_coords(
                t_g_ld * p_t + dt_ld, h_g_ld * p_h + dh_ld, w_g_ld * p_w + dw_ld, c_ld, gh * p_h, gw * p_w, c_in
            );
        }
        return pix_ptr + static_cast<size_t>(k_step) * static_cast<size_t>(c_in);
    }
    const int hw_vol = p_h * p_w;
    const int tmp_ld = div_pos_i32(p_ld, gw);
    const int w_g_ld = p_ld - tmp_ld * gw;
    const int t_g_ld = div_pos_i32(tmp_ld, gh);
    const int h_g_ld = tmp_ld - t_g_ld * gh;
    return base_pix + vision_patch_pix_off(
        k_nxt, p_t * hw_vol, hw_vol, p_w, t_g_ld * p_t, h_g_ld * p_h, w_g_ld * p_w, gh * p_h, gw * p_w, c_in
    );
}

__device__ __forceinline__ bool vision_ptr_vec4_ok(const float* p_a, const float* p_b, int dim) {
    return ((dim & 3) == 0)
        && (((reinterpret_cast<uintptr_t>(p_a) | reinterpret_cast<uintptr_t>(p_b)) & 15u) == 0u);
}

// Spatio-temporal patchify conv (`weight` laid out as `[c_in * p_t * p_h * p_w, d_out]` for 1.0x coalesced LDG/STG).
// Zero-grid-change vec4 path maps 4 warps x 8 patches = 32 patches/CTA x 256 outputs/CTA (2x float4/thread),
// broadcasting pixels via warp-uniform __shfl_sync(0xFFFFFFFFu) (1 SHFL per 8 FFMA, 0 K-loop BAR.SYNC/SMEM).
template <typename Policy>
__device__ __forceinline__ void vision_patch_embed_conv_impl(
    const float* __restrict__ src_pixels,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const int32_t* __restrict__ grid_thw,
    const int32_t* __restrict__ cu_seqlens,
    // FP32_BOUNDARY(reason=host_boundary, proof=Patch-embedding output tokens [total_tokens, d_out] in FP32; 0 ATOM/RED)
    float* __restrict__ out_tokens,
    int n_imgs,
    int c_in,
    int p_t,
    int p_h,
    int p_w,
    int d_out
) {
    constexpr int kThreads = static_cast<int>(Policy::kThreads);
    constexpr int kWarps = kThreads / 32;
    constexpr int kTileM = 8;
    constexpr int kStepK = 32 / kTileM;
    constexpr int kCtaM = kWarps * kTileM;
    constexpr int kTileK = 24;

    const int img_id = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (img_id >= n_imgs || p_t <= 0 || p_h <= 0 || p_w <= 0 || c_in <= 0 || d_out <= 0) {
        return;
    }
    const int tok0 = cu_seqlens[img_id];
    const int img_toks = cu_seqlens[img_id + 1] - tok0;
    if (img_toks <= 0) {
        return;
    }
    int gh = 0;
    int gw = 0;
    if (!vision_load_grid_hw(grid_thw, img_id, gh, gw)) {
        return;
    }

    const bool use_vec4 = vision_ptr_vec4_ok(weight, out_tokens, d_out)
        && (kThreads == 128)
        && (bias == nullptr || ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u));

    const int total_n_tiles = (d_out + 127) >> 7;
    const int total_m_tiles = (img_toks + kCtaM - 1) / kCtaM;
    const int cta_lin = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    const int p_idx_sc = static_cast<int>(blockIdx.y);
    if (use_vec4) {
        if (cta_lin >= total_n_tiles * total_m_tiles) {
            return;
        }
    } else if (p_idx_sc >= img_toks) {
        return;
    }

    const int h_full = gh * p_h;
    const int w_full = gw * p_w;
    const int hw_vol = p_h * p_w;
    const int thw_vol = p_t * hw_vol;
    const int k_vol = c_in * thw_vol;
    const float* base_pix = src_pixels + static_cast<size_t>(
        vision_img_pixel_base(grid_thw, img_id, lane, p_t, p_h, p_w, c_in)
    );

    if (use_vec4) {
        const int m_tile = div_pos_i32(cta_lin, total_n_tiles);
        const int n_tile = cta_lin - m_tile * total_n_tiles;
        const int m_base = m_tile * kCtaM + wid * kTileM;
        const int oc0 = n_tile * 32 + lane;
        const int oc0_idx = oc0 * 4;
        const bool valid0 = (oc0_idx < d_out);

        const int m_ld = lane & (kTileM - 1);
        const int dk = lane >> 3;
        const int p_ld = m_base + m_ld;
        const bool p_ld_ok = (p_ld < img_toks);

        const float4 b0 = (valid0 && bias != nullptr)
            ? *reinterpret_cast<const float4*>(bias + oc0_idx)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc0[kTileM];
#pragma unroll
        for (int mi = 0; mi < kTileM; ++mi) {
            acc0[mi] = b0;
        }

        const float4* w0_ptr = reinterpret_cast<const float4*>(weight) + static_cast<size_t>(valid0 ? oc0 : 0);
        float4 w0_cur = *w0_ptr;
        int c_ld = 0;
        int dt_ld = 0;
        int dh_ld = 0;
        int dw_ld = 0;
        const float* pix_ptr = base_pix;
        float p_cur = 0.0f;
        if (p_ld_ok && dk < k_vol) {
            const int tmp_ld = div_pos_i32(p_ld, gw);
            const int w_g_ld = p_ld - tmp_ld * gw;
            const int t_g_ld = div_pos_i32(tmp_ld, gh);
            const int h_g_ld = tmp_ld - t_g_ld * gh;
            vision_patch_pix_coords(dk, thw_vol, hw_vol, p_w, c_ld, dt_ld, dh_ld, dw_ld);
            pix_ptr = base_pix + vision_patch_pix_off_coords(
                t_g_ld * p_t + dt_ld, h_g_ld * p_h + dh_ld, w_g_ld * p_w + dw_ld, c_ld, h_full, w_full, c_in
            );
            p_cur = *pix_ptr;
        }
        const int k_safe = (k_vol > kStepK) ? ((k_vol - 1) & ~(kStepK - 1)) : 0;
#pragma unroll 1
        for (int k0 = 0; k0 < k_safe; k0 += kStepK) {
            const int k_nxt = k0 + kStepK + dk;
            float p_nxt = 0.0f;
            if (p_ld_ok && k_nxt < k_vol) {
                pix_ptr = vision_step_pix_ptr(
                    base_pix, pix_ptr, k_nxt, k_vol, kStepK, p_ld_ok,
                    p_ld, gh, gw, p_t, p_h, p_w, c_in,
                    c_ld, dt_ld, dh_ld, dw_ld
                );
                p_nxt = *pix_ptr;
            }
#pragma unroll 2
            for (int ks = 0; ks < kStepK; ++ks) {
                vision_step_shfl_row_fast(acc0, p_cur, ks, d_out >> 2, w0_ptr, w0_cur);
            }
            p_cur = p_nxt;
        }
#pragma unroll 1
        for (int ks = 0; ks < k_vol - k_safe; ++ks) {
            vision_step_shfl_row(acc0, p_cur, ks, k_safe + ks + 1, k_vol, d_out >> 2, w0_ptr, w0_cur);
        }

        const int ep_img = static_cast<int>(blockIdx.z);
        const int ep_tok0 = cu_seqlens[ep_img];
        const int ep_toks = cu_seqlens[ep_img + 1] - ep_tok0;
        const int ep_ntiles = (d_out + 127) >> 7;
        const int ep_lin = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
        const int ep_mt = div_pos_i32(ep_lin, ep_ntiles);
        const int ep_oc0 = ((ep_lin - ep_mt * ep_ntiles) * 32 + lane) * 4;
        vision_store_vec4_tile(out_tokens, ep_tok0, ep_toks, d_out, ep_mt * kCtaM + wid * kTileM, ep_oc0, ep_oc0 < d_out, acc0);
        return;
    }

    const int oc_base = static_cast<int>(blockIdx.x) * kThreads + tid;
    const bool valid_sc = (oc_base < d_out);
    float acc_sc = (valid_sc && bias != nullptr) ? bias[oc_base] : 0.0f;

#pragma unroll 1
    for (int k0 = 0; k0 < k_vol; k0 += kTileK) {
        const int tile_n = min(kTileK, k_vol - k0);
        float pv = 0.0f;
        if (lane < tile_n) {
            const int tmp = div_pos_i32(p_idx_sc, gw);
            const int t_g = div_pos_i32(tmp, gh);
            pv = base_pix[vision_patch_pix_off(
                k0 + lane, thw_vol, hw_vol, p_w, t_g * p_t, (tmp - t_g * gh) * p_h, (p_idx_sc - tmp * gw) * p_w, h_full, w_full, c_in
            )];
        }
#pragma unroll 1
        for (int j = 0; j < tile_n; ++j) {
            const float px = __shfl_sync(0xFFFFFFFFu, pv, j);
            if (valid_sc) {
                acc_sc = fmaf(px, weight[static_cast<size_t>(k0 + j) * static_cast<size_t>(d_out) + static_cast<size_t>(oc_base)], acc_sc);
            }
        }
    }

    if (valid_sc) {
        out_tokens[static_cast<size_t>(cu_seqlens[img_id] + p_idx_sc) * static_cast<size_t>(d_out) + static_cast<size_t>(oc_base)] = acc_sc;
    }
}
// @section:end vision_patch_embed

// @section:begin vision_bsearch_helper
// O(log n_imgs) bounded binary search over monotonic cu_seqlens (scaled by div_factor for spatial merge).
__device__ __forceinline__ int vision_find_img_bsearch(
    const int32_t* __restrict__ cu_seqlens, int n_imgs, int idx, int div_factor, int& tok0, int& grp0
) {
    int lo = 0;
    int hi = n_imgs - 1;
    int found = -1;
    for (int step = 0; step < 32; ++step) {
        if (lo > hi || found >= 0) {
            break;
        }
        const int mid = (lo + hi) >> 1;
        const int s0 = cu_seqlens[mid];
        const int s1 = cu_seqlens[mid + 1];
        const int g0 = (div_factor == 1) ? s0 : (s0 / div_factor);
        const int g1 = (div_factor == 1) ? s1 : (s1 / div_factor);
        if (idx < g0) {
            hi = mid - 1;
        } else if (idx >= g1) {
            lo = mid + 1;
        } else {
            tok0 = s0;
            grp0 = g0;
            found = mid;
        }
    }
    return found;
}
// @section:end vision_bsearch_helper

// @section:begin vision_mrope_2d
// 2D/3D multimodal RoPE over ragged grid_thw + cu_seqlens (binary search, explicit mrope_w, pure-FP32 double-float exp2 + CW sincos).
template <typename Policy>
__device__ __forceinline__ void vision_mrope_2d_impl(
    const float* __restrict__ x_in,
    const int32_t* __restrict__ grid_thw,
    const int32_t* __restrict__ cu_seqlens,
    // FP32_BOUNDARY(reason=host_boundary, proof=M-RoPE rotated activations [total_tokens, n_heads, head_dim] in FP32; 0 ATOM/RED)
    float* __restrict__ x_out,
    int n_imgs,
    int total_tokens,
    int n_heads,
    int head_dim,
    int mrope_t,
    int mrope_h,
    int mrope_w,
    double neg_two_log2_theta_over_d
) {
    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int half_d = head_dim >> 1;
    if (tok >= total_tokens || half_d <= 0 || n_heads <= 0 || n_imgs <= 0) {
        return;
    }
    int tok0 = 0;
    int grp0 = 0;
    const int img_id = vision_find_img_bsearch(cu_seqlens, n_imgs, tok, 1, tok0, grp0);
    if (img_id < 0) {
        return;
    }
    int gh = 0;
    int gw = 0;
    if (!vision_load_grid_hw(grid_thw, img_id, gh, gw)) {
        return;
    }
    const int p_idx = tok - tok0;
    const int tmp = div_pos_i32(p_idx, gw);
    const int w_pos = p_idx - tmp * gw;
    const int t_pos = div_pos_i32(tmp, gh);
    const int h_pos = tmp - t_pos * gh;
    const int th_cut = mrope_t + mrope_h;
    const int thw_cut = th_cut + max(0, mrope_w);
    const int total_pairs = n_heads * half_d;
    const RopeDf32 log_step = rope_df_from_f64(neg_two_log2_theta_over_d);

    for (int idx = tid; idx < total_pairs; idx += Policy::kThreads) {
        const int h = idx / half_d;
        const int pair = idx - h * half_d;
        const size_t base = (static_cast<size_t>(tok) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
        const float x0 = x_in[base + static_cast<size_t>(pair)];
        const float x1 = x_in[base + static_cast<size_t>(pair + half_d)];
        if (pair >= thw_cut) {
            x_out[base + static_cast<size_t>(pair)] = x0;
            x_out[base + static_cast<size_t>(pair + half_d)] = x1;
            continue;
        }
        const int pos = (pair < mrope_t) ? t_pos : ((pair < th_cut) ? h_pos : w_pos);
        const RopeDf32 freq = rope_exp2_df32(rope_df_mul(rope_df_from_i32(pair), log_step));
        float s = 0.0f;
        float c = 0.0f;
        rope_sincos_cw_df32(rope_df_mul(rope_df_from_i32(pos), freq), s, c);
        x_out[base + static_cast<size_t>(pair)] = fmaf(x0, c, -x1 * s);
        x_out[base + static_cast<size_t>(pair + half_d)] = fmaf(x0, s, x1 * c);
    }
}
// @section:end vision_mrope_2d

// @section:begin vision_spatial_merge
// Spatial (merge_h x merge_w) pixel shuffle / token merger (binary search cu_seqlens, aligned float4 copy, 0 ATOM/RED).
template <typename Policy>
__device__ __forceinline__ void vision_spatial_merge_impl(
    const float* __restrict__ src_tokens,
    const int32_t* __restrict__ grid_thw,
    const int32_t* __restrict__ cu_seqlens,
    // FP32_BOUNDARY(reason=host_boundary, proof=Merged spatial tokens [total_merged, merge_h*merge_w*d_dim] in FP32; 0 ATOM/RED)
    float* __restrict__ out_merged,
    int n_imgs,
    int total_merged_tokens,
    int d_dim,
    int merge_h,
    int merge_w
) {
    const int m_tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int mh_mw = merge_h * merge_w;
    if (m_tok >= total_merged_tokens || d_dim <= 0 || merge_h <= 0 || merge_w <= 0 || n_imgs <= 0) {
        return;
    }
    int tok0 = 0;
    int m0 = 0;
    const int img_id = vision_find_img_bsearch(cu_seqlens, n_imgs, m_tok, mh_mw, tok0, m0);
    if (img_id < 0) {
        return;
    }
    int gh = 0;
    int gw = 0;
    if (!vision_load_grid_hw(grid_thw, img_id, gh, gw)) {
        return;
    }
    const int gh_m = gh / merge_h;
    const int gw_m = gw / merge_w;
    if (gh_m <= 0 || gw_m <= 0) {
        return;
    }
    const int m_idx = m_tok - m0;
    const int wm = m_idx % gw_m;
    const int tmp = m_idx / gw_m;
    const int hm = tmp % gh_m;
    const int t_g = tmp / gh_m;
    const size_t out_row = static_cast<size_t>(m_tok) * static_cast<size_t>(mh_mw) * static_cast<size_t>(d_dim);
    const bool use_vec4 = ((d_dim & 3) == 0)
        && (((reinterpret_cast<uintptr_t>(src_tokens) | reinterpret_cast<uintptr_t>(out_merged)) & 15u) == 0u);
    const int d_vec = d_dim >> 2;

    for (int dh = 0; dh < merge_h; ++dh) {
        const int h_s = hm * merge_h + dh;
        for (int dw = 0; dw < merge_w; ++dw) {
            const int w_s = wm * merge_w + dw;
            const int src_tok = tok0 + (t_g * gh + h_s) * gw + w_s;
            const size_t src_row = static_cast<size_t>(src_tok) * static_cast<size_t>(d_dim);
            const size_t dst_base = out_row + static_cast<size_t>(dh * merge_w + dw) * static_cast<size_t>(d_dim);
            if (use_vec4) {
                const float4* s4 = reinterpret_cast<const float4*>(src_tokens + src_row);
                float4* d4 = reinterpret_cast<float4*>(out_merged + dst_base);
                for (int d = tid; d < d_vec; d += Policy::kThreads) {
                    d4[d] = s4[d];
                }
            } else {
                for (int d = tid; d < d_dim; d += Policy::kThreads) {
                    out_merged[dst_base + static_cast<size_t>(d)] = src_tokens[src_row + static_cast<size_t>(d)];
                }
            }
        }
    }
}
// @section:end vision_spatial_merge

}  // namespace gpu_triage_cg
