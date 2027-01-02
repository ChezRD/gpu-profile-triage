#pragma once
// Autonomous CPU<->GPU SPSC command/response ring controllers and lock-free VRAM MoE streaming ring:
//   - ring_poll_ctrl       : single-thread SPSC command poll, full command dispatch (decode/prefill/verify/
//                            train/moe/cancel/indexed-prefill/kv-prefetch/kv-evict/reset/shutdown/nop),
//                            4 KiB CgKvPageXferSlot emission, real CG_STATUS_* output, idle-park and watchdog.
//   - ring_commit_ctrl     : single-thread response publish, NaN/Inf fault check, zero-cost telemetry gate
//                            (0 globaltimer reads/writes/atomics when telemetry_mask == 0), system release fence.
//   - moe_vram_ring_stream : alignas(32) 160B MoeGroupTile with live dev/scale/route pointers, 1-warp
//                            __ballot_sync+__popc chunked order-preserving tier partition (full n_slots, 0 SMEM,
//                            0 BAR.SYNC), parallel LRU victim pick with anchor protection & fail-closed -1,
//                            <50% prefetch circuit breaker, VRAM mailbox ld.acquire.gpu wait, 32B-aligned scale
//                            stride, single-__umulhi div, dp4a GEMM, and multi-CTA atomic slot release counter.
// Zero arch-conditional guards, zero switch, zero cudaEventSynchronize, zero SKU hardcodes.

#include <cstdint>

namespace gpu_triage_cg {

// @section:begin ring_poll_ctrl
__device__ __forceinline__ void ring_poll_publish_ctrl(
    CgHostGpuRingHeader* __restrict__ hdr,
    int32_t* __restrict__ d_m_ptr,
    int32_t* __restrict__ d_exec_flag,
    uint32_t* __restrict__ d_fault_out,
    uint32_t* __restrict__ d_cmd_status_out,
    uint32_t gpu_state,
    int32_t active_m,
    int32_t exec_flag,
    uint32_t fault_code,
    uint32_t cmd_status,
    uint64_t in_tail,
    bool advance_tail
) {
    hdr->gpu_state = gpu_state;
    hdr->active_m = active_m;
    *d_m_ptr = active_m;
    *d_exec_flag = exec_flag;
    *d_fault_out = fault_code;
    if (d_cmd_status_out != nullptr) {
        *d_cmd_status_out = cmd_status;
    }
    __threadfence_system();
    if (advance_tail) {
        ring_st_rel_sys_u64(&hdr->in_tail, in_tail + 1ULL);
    }
}

__device__ __forceinline__ void ring_poll_ctrl_impl(
    CgHostGpuRingHeader* __restrict__ hdr,
    const CgRingCmdSlot* __restrict__ cmd_ring,
    CgRingCmdSlot* __restrict__ d_out_cmd,
    CgKvPageXferSlot* __restrict__ d_kv_xfer_out,
    int32_t* __restrict__ d_m_ptr,
    uint64_t* __restrict__ d_cancel_seq_out,
    uint32_t* __restrict__ d_fault_out,
    uint32_t* __restrict__ d_cmd_status_out,
    int32_t* __restrict__ d_exec_flag,
    uint64_t kv_dev_base_ptr,
    uint64_t kv_host_base_ptr,
    uint64_t last_step_ns,
    int32_t max_active_m,
    uint32_t watchdog_us
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) {
        return;
    }
    const uint64_t in_tail = hdr->in_tail;
    uint32_t pub_state = hdr->gpu_state;
    int32_t pub_m = 0;
    int32_t pub_exec = 0;
    uint32_t pub_fault = hdr->fault_code;
    uint32_t pub_status = static_cast<uint32_t>(CG_STATUS_OK);
    bool pub_adv = false;
    bool handled = false;
    if (ring_ld_acq_sys_u32(&hdr->stop_flag) != 0u) {
        pub_state = static_cast<uint32_t>(CG_GPU_PARKED);
        pub_status = static_cast<uint32_t>(CG_STATUS_EOS);
        handled = true;
    } else if (ring_ld_acq_sys_u64(&hdr->in_head) <= in_tail) {
        pub_state = static_cast<uint32_t>(CG_GPU_IDLE);
        const uint32_t park_us = hdr->idle_park_us;
        if (park_us > 0u && last_step_ns > 0ULL) {
            const uint64_t now_ns = ring_globaltimer_ns();
            if (now_ns > last_step_ns && (now_ns - last_step_ns) >= static_cast<uint64_t>(park_us) * 1000ULL) {
                pub_fault = static_cast<uint32_t>(CG_FAULT_IDLE_PARK);
                hdr->fault_code = pub_fault;
                pub_state = static_cast<uint32_t>(CG_GPU_PARKED);
            }
        }
        pub_status = static_cast<uint32_t>(pub_fault != 0u ? CG_STATUS_FAULT : CG_STATUS_OK);
        handled = true;
    } else if (watchdog_us > 0u && last_step_ns > 0ULL) {
        const uint64_t now_ns = ring_globaltimer_ns();
        if (now_ns > last_step_ns && (now_ns - last_step_ns) >= static_cast<uint64_t>(watchdog_us) * 1000ULL) {
            pub_fault = static_cast<uint32_t>(CG_FAULT_WATCHDOG_TIMEOUT);
            hdr->fault_code = pub_fault;
            pub_state = static_cast<uint32_t>(CG_GPU_FAULT);
            pub_status = static_cast<uint32_t>(CG_STATUS_FAULT);
            handled = true;
        }
    }
    if (!handled) {
        const uint32_t slot = static_cast<uint32_t>(in_tail & static_cast<uint64_t>(hdr->capacity_mask));
        const CgRingCmdSlot cmd = cmd_ring[slot];
        d_out_cmd[0] = cmd;
        const uint32_t kind = cmd.cmd_kind;
        const bool is_idx_pf = (kind == static_cast<uint32_t>(CG_CMD_INDEXED_PREFILL));
        const bool is_kv_pf = (kind == static_cast<uint32_t>(CG_CMD_KV_PREFETCH_PAGES));
        const bool is_kv_ev = (kind == static_cast<uint32_t>(CG_CMD_KV_EVICT_PAGES));
        if (kind == static_cast<uint32_t>(CG_CMD_RESET_FAULT)) {
            pub_fault = static_cast<uint32_t>(CG_FAULT_NONE);
            hdr->fault_code = pub_fault;
            pub_state = static_cast<uint32_t>(CG_GPU_RUNNING);
            pub_adv = true;
        } else if (kind == static_cast<uint32_t>(CG_CMD_SHUTDOWN)) {
            pub_state = static_cast<uint32_t>(CG_GPU_PARKED);
            pub_status = static_cast<uint32_t>(CG_STATUS_EOS);
            pub_adv = true;
        } else if (kind == static_cast<uint32_t>(CG_CMD_CANCEL_SEQ)) {
            if (d_cancel_seq_out != nullptr) {
                d_cancel_seq_out[0] = cmd.seq_id;
            }
            pub_status = static_cast<uint32_t>(CG_STATUS_CANCELLED);
            pub_adv = true;
        } else if (pub_fault != static_cast<uint32_t>(CG_FAULT_NONE)) {
            pub_state = static_cast<uint32_t>(CG_GPU_FAULT);
            pub_status = static_cast<uint32_t>(CG_STATUS_FAULT);
            pub_adv = true;
        } else if (cmd.active_m < 0 || (max_active_m > 0 && cmd.active_m > max_active_m)) {
            pub_fault = static_cast<uint32_t>(CG_FAULT_OOB_SLOT);
            hdr->fault_code = pub_fault;
            pub_state = static_cast<uint32_t>(CG_GPU_FAULT);
            pub_status = static_cast<uint32_t>(CG_STATUS_FAULT);
            pub_adv = true;
        } else if (kind == static_cast<uint32_t>(CG_CMD_NOP)) {
            pub_fault = static_cast<uint32_t>(CG_FAULT_NONE);
            pub_adv = true;
        } else if (kind == static_cast<uint32_t>(CG_CMD_INFER_DECODE) ||
                   kind == static_cast<uint32_t>(CG_CMD_INFER_PREFILL) ||
                   kind == static_cast<uint32_t>(CG_CMD_MOE_SLOT_READY)) {
            pub_state = static_cast<uint32_t>(CG_GPU_RUNNING);
            pub_m = cmd.active_m;
            pub_exec = 1;
            pub_fault = static_cast<uint32_t>(CG_FAULT_NONE);
        } else if (kind == static_cast<uint32_t>(CG_CMD_SPEC_VERIFY)) {
            pub_state = static_cast<uint32_t>(CG_GPU_RUNNING);
            pub_m = cmd.active_m;
            pub_exec = 1;
            pub_fault = static_cast<uint32_t>(CG_FAULT_NONE);
            pub_status = static_cast<uint32_t>(((cmd.flags & 1u) != 0u) ? CG_STATUS_ROLLBACK_KV : CG_STATUS_OK);
        } else if (kind == static_cast<uint32_t>(CG_CMD_TRAIN_STEP)) {
            const bool lr_bad = !(cmd.lr_f32 == cmd.lr_f32) || (fabsf(cmd.lr_f32) == INFINITY) || (cmd.lr_f32 < 0.0f);
            const bool wd_bad = !(cmd.wd_f32 == cmd.wd_f32) || (fabsf(cmd.wd_f32) == INFINITY) || (cmd.wd_f32 < 0.0f);
            if (lr_bad || wd_bad) {
                pub_fault = static_cast<uint32_t>(CG_FAULT_NAN_GRAD);
                hdr->fault_code = pub_fault;
                pub_state = static_cast<uint32_t>(CG_GPU_FAULT);
                pub_status = static_cast<uint32_t>(CG_STATUS_FAULT);
                pub_adv = true;
            } else {
                pub_state = static_cast<uint32_t>(CG_GPU_RUNNING);
                pub_m = cmd.active_m;
                pub_exec = 1;
                pub_fault = static_cast<uint32_t>(CG_FAULT_NONE);
            }
        } else if (is_idx_pf || is_kv_pf || is_kv_ev) {
            const uint32_t req_page_b = cmd.grad_accum_steps;
            if (((req_page_b & 4095u) != 0u) || ((cmd.payload_offset & 4095ULL) != 0ULL)) {
                pub_fault = static_cast<uint32_t>(CG_FAULT_OOB_SLOT);
                hdr->fault_code = pub_fault;
                pub_state = static_cast<uint32_t>(CG_GPU_FAULT);
                pub_status = static_cast<uint32_t>(CG_STATUS_FAULT);
                pub_adv = true;
            } else {
                if (d_kv_xfer_out != nullptr) {
                    CgKvPageXferSlot xfer{};
                    xfer.dev_page_ptr = (kv_dev_base_ptr != 0ULL) ? (kv_dev_base_ptr + cmd.payload_offset) : 0ULL;
                    xfer.host_pinned_ptr = (kv_host_base_ptr != 0ULL) ? (kv_host_base_ptr + cmd.payload_offset) : 0ULL;
                    xfer.seq_id = static_cast<uint32_t>(cmd.seq_id & 0xFFFFFFFFu);
                    xfer.logical_page_idx = cmd.kv_page_base;
                    xfer.layer_id = static_cast<uint16_t>(cmd.batch_id & 0xFFFF);
                    xfer.kv_codec_id = static_cast<uint16_t>(cmd.flags & 0xFFFFu);
                    xfer.direction = is_kv_ev ? 1u : 0u;
                    xfer.n_pages = static_cast<uint16_t>((cmd.active_m > 0 && cmd.active_m <= 65535) ? cmd.active_m : 1);
                    xfer.page_bytes = (req_page_b >= 4096u) ? req_page_b : 4096u;
                    xfer.flags = (cmd.flags >> 16u) | (is_idx_pf ? 4u : 0u);
                    xfer.ready_seq = is_kv_ev ? 0ULL : (in_tail + 1ULL);
                    xfer.consumed_seq = is_kv_ev ? (in_tail + 1ULL) : 0ULL;
                    xfer.reserved = 0ULL;
                    d_kv_xfer_out[0] = xfer;
                }
                pub_state = static_cast<uint32_t>(CG_GPU_RUNNING);
                pub_m = cmd.active_m;
                pub_exec = 1;
                pub_fault = static_cast<uint32_t>(CG_FAULT_NONE);
                pub_status = static_cast<uint32_t>(is_kv_pf ? CG_STATUS_NEED_PAGES : CG_STATUS_OK);
            }
        } else {
            pub_fault = static_cast<uint32_t>(CG_FAULT_OOB_SLOT);
            hdr->fault_code = pub_fault;
            pub_state = static_cast<uint32_t>(CG_GPU_FAULT);
            pub_status = static_cast<uint32_t>(CG_STATUS_FAULT);
            pub_adv = true;
        }
    }
    ring_poll_publish_ctrl(
        hdr, d_m_ptr, d_exec_flag, d_fault_out, d_cmd_status_out,
        pub_state, pub_m, pub_exec, pub_fault, pub_status, in_tail, pub_adv
    );
}
// @section:end ring_poll_ctrl

// @section:begin ring_commit_ctrl
__device__ __forceinline__ void ring_commit_ctrl_impl(
    CgHostGpuRingHeader* __restrict__ hdr,
    CgRingRespSlot* __restrict__ resp_ring,
    CgTelemetryEvent* __restrict__ telem_ring,
    const int32_t* __restrict__ d_out_token,
    const float* __restrict__ d_metric_a,
    const float* __restrict__ d_metric_b,
    const uint16_t* __restrict__ d_expert_ids,
    const uint16_t* __restrict__ d_expert_loads,
    uint64_t seq_id,
    int32_t active_m,
    int32_t layer_id,
    int32_t top_k,
    int32_t status_in,
    int32_t accept_len
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) {
        return;
    }
    const float ma = (d_metric_a != nullptr) ? d_metric_a[0] : 0.0f;
    const float mb = (d_metric_b != nullptr) ? d_metric_b[0] : 0.0f;
    const bool ma_bad = !(ma == ma) || (fabsf(ma) == INFINITY);
    const bool mb_bad = !(mb == mb) || (fabsf(mb) == INFINITY);
    uint32_t fault = hdr->fault_code;
    uint16_t eff_status = static_cast<uint16_t>(status_in);
    if (ma_bad || mb_bad) {
        const bool is_train = (hdr->mode_flags & 1u) != 0u;
        fault = static_cast<uint32_t>(is_train ? CG_FAULT_NAN_GRAD : CG_FAULT_INF_LOGIT);
        hdr->fault_code = fault;
        hdr->gpu_state = static_cast<uint32_t>(CG_GPU_FAULT);
        eff_status = static_cast<uint16_t>(CG_STATUS_FAULT);
    }
    const uint64_t out_head = hdr->out_head;
    const uint32_t rslot = static_cast<uint32_t>(out_head & static_cast<uint64_t>(hdr->capacity_mask));
    CgRingRespSlot resp{};
    resp.seq_id = seq_id;
    resp.out_token_id = (d_out_token != nullptr) ? d_out_token[0] : 0;
    resp.status = eff_status;
    resp.accept_len = static_cast<uint16_t>(accept_len);
    resp.logprob_f32 = ma;
    resp.loss_f32 = ma;
    resp.grad_norm_f32 = mb;
    resp.scale_heal_alpha = 1.0f;
    resp_ring[rslot] = resp;

    // Strict zero-cost telemetry gate: when telemetry_mask == 0, zero timer reads, writes, or atomics.
    const uint32_t tmask = hdr->telemetry_mask;
    const uint64_t cur_steps = hdr->completed_steps;
    if (tmask != 0u && telem_ring != nullptr) {
        const uint64_t t_head = hdr->telemetry_head;
        const uint32_t t_slot = static_cast<uint32_t>(t_head & static_cast<uint64_t>(hdr->telemetry_cap_mask));
        CgTelemetryEvent ev{};
        ev.globaltimer_ns = ring_globaltimer_ns();
        ev.step_id = cur_steps;
        ev.event_kind = static_cast<uint16_t>(
            (fault != 0u) ? CG_TELEM_FAULT_TRACE : ((tmask & CG_TELEM_MOE_EXPERTS) ? CG_TELEM_MOE_EXPERTS : (tmask & 0xFFFFu))
        );
        ev.layer_id = static_cast<uint16_t>(layer_id);
        ev.active_m = static_cast<uint16_t>(active_m);
        ev.top_k_or_fault = static_cast<uint16_t>((fault != 0u) ? fault : static_cast<uint32_t>(top_k));
        ev.metric_a = ma;
        ev.metric_b = mb;
        const int n_exp = (top_k < 8) ? ((top_k > 0) ? top_k : 0) : 8;
        if (d_expert_ids != nullptr && d_expert_loads != nullptr) {
            for (int i = 0; i < n_exp; ++i) {
                ev.expert_ids[i] = d_expert_ids[i];
                ev.expert_loads[i] = d_expert_loads[i];
            }
        }
        telem_ring[t_slot] = ev;
        hdr->telemetry_head = t_head + 1ULL;
    }

    const uint64_t in_tail = hdr->in_tail;
    hdr->completed_steps = cur_steps + 1ULL;
    __threadfence_system();
    ring_st_rel_sys_u64(&hdr->in_tail, in_tail + 1ULL);
    ring_st_rel_sys_u64(&hdr->out_head, out_head + 1ULL);
}
// @section:end ring_commit_ctrl

// @section:begin moe_vram_ring_stream
// Cacheline-aligned 160 B group descriptor with 32 B-aligned scale stride contract.
struct alignas(32) MoeGroupTile {
    uint32_t expert_id;
    uint32_t slot_id;
    uint32_t item_base;
    uint32_t count;
    uint32_t m_tiles;
    uint32_t flags;
    uint32_t scale_stride_bytes;
    uint32_t reserved0;
    uint64_t dev_hi_ptr;
    uint64_t dev_lo_ptr;
    uint64_t scale_ptr;
    uint64_t route_ptr;
    uint32_t task_ids[24];
};
static_assert(sizeof(MoeGroupTile) == 160u && alignof(MoeGroupTile) == 32u, "MoeGroupTile must be 160B alignas(32)");

enum MoeCacheState : uint32_t {
    MOE_CACHE_FREE = 0u,
    MOE_CACHE_FILLING = 1u,
    MOE_CACHE_VALID = 2u
};

__device__ __forceinline__ uint64_t moe_victim_key(uint64_t last_step, uint32_t slot_id) {
    return (last_step << 16u) | static_cast<uint64_t>(slot_id & 0xFFFFu);
}

__device__ __forceinline__ int moe_prefetch_enabled(uint32_t cache_hits, uint32_t total_lookups) {
    return (total_lookups == 0u || (cache_hits * 2u >= total_lookups)) ? 1 : 0;
}

// 1-warp chunked order-preserving tier partition over full n_tasks (0 SMEM, 0 ATOM, 0 BAR.SYNC).
__device__ __forceinline__ void moe_tier_partition_warp(
    const int32_t* __restrict__ task_resident,
    int32_t* __restrict__ task_to_pos,
    int n_tasks,
    int lane,
    int& out_n_hit
) {
    int total_hits = 0;
    for (int base = 0; base < n_tasks; base += 32) {
        const int idx = base + lane;
        const bool valid = (idx < n_tasks);
        const bool is_hit = valid && (task_resident[idx] != 0);
        total_hits += __popc(__ballot_sync(0xFFFFFFFFu, is_hit));
    }
    out_n_hit = total_hits;
    int hit_off = 0;
    int miss_off = total_hits;
    const uint32_t lane_lt = (lane == 0) ? 0u : ((1u << static_cast<uint32_t>(lane)) - 1u);
    for (int base = 0; base < n_tasks; base += 32) {
        const int idx = base + lane;
        const bool valid = (idx < n_tasks);
        const bool is_hit = valid && (task_resident[idx] != 0);
        const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, is_hit);
        const uint32_t miss_mask = __ballot_sync(0xFFFFFFFFu, valid && !is_hit);
        if (valid) {
            task_to_pos[idx] = is_hit
                ? (hit_off + __popc(hit_mask & lane_lt))
                : (miss_off + __popc(miss_mask & lane_lt));
        }
        hit_off += __popc(hit_mask);
        miss_off += __popc(miss_mask);
    }
}

// Parallel LRU victim selection protecting num_anchor_slots (1 decode, 0 prefill); returns -1 on overflow/starvation.
__device__ __forceinline__ int moe_lru_pick_victim_warp(
    const uint32_t* __restrict__ cache_states,
    const uint64_t* __restrict__ cache_last_step,
    int n_cache_slots,
    int num_anchor_slots,
    int lane
) {
    const int eff_slots = (n_cache_slots > num_anchor_slots) ? n_cache_slots : 0;
    if (eff_slots <= 0) {
        return -1;
    }
    uint64_t best_key = 0xFFFFFFFFFFFFFFFFULL;
    int best_slot = -1;
    for (int s = num_anchor_slots + lane; s < eff_slots; s += 32) {
        const uint32_t st = cache_states[s];
        uint64_t key = 0xFFFFFFFFFFFFFFFFULL;
        if (st == static_cast<uint32_t>(MOE_CACHE_FREE)) {
            key = moe_victim_key(0ULL, static_cast<uint32_t>(s));
        } else if (st == static_cast<uint32_t>(MOE_CACHE_VALID)) {
            key = moe_victim_key(cache_last_step[s] + 1ULL, static_cast<uint32_t>(s));
        }
        if (key < best_key) {
            best_key = key;
            best_slot = s;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_key, off);
        const int os = __shfl_xor_sync(0xFFFFFFFFu, best_slot, off);
        if (ok < best_key || (ok == best_key && os >= 0 && (best_slot < 0 || os < best_slot))) {
            best_key = ok;
            best_slot = os;
        }
    }
    return best_slot;
}

struct MoeVramRingMeta {
    MoeGroupTile* __restrict__ group_tiles;
    int32_t* __restrict__ task_to_pos;
    int32_t* __restrict__ n_groups;
    int32_t* __restrict__ lru_victim;
    int32_t* __restrict__ prefetch_ok;
    uint32_t* __restrict__ fault_out;
};

__device__ __forceinline__ void moe_vram_ring_emit_meta(
    const CgMoeVramRingDesc* __restrict__ ring_desc,
    const int32_t* __restrict__ slot_experts,
    const int32_t* __restrict__ slot_to_ring,
    const int32_t* __restrict__ task_resident,
    const uint32_t* __restrict__ cache_states,
    const uint64_t* __restrict__ cache_last_step,
    const float* __restrict__ w_scales,
    const float* __restrict__ route_weights,
    const MoeVramRingMeta& meta,
    int ring_depth,
    int n_slots,
    int n_dim,
    int n_cache_slots,
    int num_anchor_slots,
    int lane
) {
    int n_hit = 0;
    moe_tier_partition_warp(task_resident, meta.task_to_pos, n_slots, lane, n_hit);
    const int victim = moe_lru_pick_victim_warp(cache_states, cache_last_step, n_cache_slots, num_anchor_slots, lane);
    const int sc_stride_el = (n_dim + 7) & ~7;
    const uint32_t sc_stride_b = static_cast<uint32_t>(sc_stride_el * 4);
    const uint32_t lane_lt = (lane == 0) ? 0u : ((1u << static_cast<uint32_t>(lane)) - 1u);
    const int n_grp_cap = static_cast<int>(CG_RING_MAX_MOE_SLOTS);
    int g_cnt = 0;
    for (int s = 0; s < n_slots; ++s) {
        const int exp_id = slot_experts[s];
        uint32_t dup_any = 0u;
        for (int p_base = 0; p_base < s; p_base += 32) {
            const int p = p_base + lane;
            const bool is_dup = (p < s) && (slot_experts[p] == exp_id);
            dup_any |= __ballot_sync(0xFFFFFFFFu, is_dup);
        }
        if (dup_any != 0u) {
            continue;
        }
        const bool emit = (g_cnt < n_grp_cap) && (meta.group_tiles != nullptr);
        MoeGroupTile* tile = emit ? (meta.group_tiles + g_cnt) : nullptr;
        const int rs = slot_to_ring[s];
        const bool rs_ok = (rs >= 0 && rs < ring_depth);
        if (emit && lane == 0) {
            tile->expert_id = static_cast<uint32_t>(exp_id);
            tile->slot_id = static_cast<uint32_t>(rs_ok ? rs : 0);
            tile->item_base = static_cast<uint32_t>(s);
            tile->scale_stride_bytes = sc_stride_b;
            tile->reserved0 = 0u;
            tile->flags = (task_resident[s] != 0) ? 1u : 0u;
            tile->dev_hi_ptr = rs_ok ? ring_desc->slots[rs].dev_hi_ptr : 0ULL;
            tile->dev_lo_ptr = rs_ok ? ring_desc->slots[rs].dev_lo_ptr : 0ULL;
            tile->scale_ptr = (w_scales != nullptr && rs_ok)
                ? reinterpret_cast<uint64_t>(w_scales + static_cast<size_t>(rs) * static_cast<size_t>(sc_stride_el))
                : 0ULL;
            tile->route_ptr = (route_weights != nullptr)
                ? reinterpret_cast<uint64_t>(route_weights + s)
                : 0ULL;
        }
        uint32_t cnt = 0u;
        for (int q_base = s; q_base < n_slots; q_base += 32) {
            const int q = q_base + lane;
            const bool match = (q < n_slots) && (slot_experts[q] == exp_id);
            const uint32_t mmask = __ballot_sync(0xFFFFFFFFu, match);
            if (emit && match) {
                const uint32_t pos = cnt + static_cast<uint32_t>(__popc(mmask & lane_lt));
                if (pos < 24u) {
                    tile->task_ids[pos] = static_cast<uint32_t>(q);
                }
            }
            cnt += static_cast<uint32_t>(__popc(mmask));
        }
        if (emit) {
            for (uint32_t zi = cnt + static_cast<uint32_t>(lane); zi < 24u; zi += 32u) {
                tile->task_ids[zi] = 0u;
            }
            if (lane == 0) {
                tile->count = cnt;
                tile->m_tiles = (cnt + 15u) >> 4u;
            }
        }
        ++g_cnt;
    }
    if (lane == 0) {
        if (meta.n_groups != nullptr) meta.n_groups[0] = g_cnt;
        if (meta.lru_victim != nullptr) meta.lru_victim[0] = victim;
        if (meta.prefetch_ok != nullptr) meta.prefetch_ok[0] = moe_prefetch_enabled(static_cast<uint32_t>(n_hit), static_cast<uint32_t>(n_slots));
    }
}

template <int kThreads, int kCtaRows, int kTileW, int kTileStride>
__device__ __forceinline__ void moe_ring_stage_tile(
    const uint4* __restrict__ w_base_u4, const uint4* __restrict__ x_base_u4,
    const int32_t* __restrict__ w_base_i32, const int32_t* __restrict__ x_base_i32,
    const int32_t* s_toks, int32_t* s_w_dst, int32_t* s_x_dst,
    int n_base, int n_dim, int k_words, int k_u4, int k0, int batch_n, bool vec16_ok, int tid
) {
    constexpr int kTileU4 = kTileW >> 2;
    const int kw_lim = min(kTileW, k_words - k0);
    if (vec16_ok) {
        const int ku_base = k0 >> 2;
        const int kk4 = tid & (kTileU4 - 1);
        const bool k4_ok = ((kk4 << 2) < kw_lim);
        const int k_off = kk4 << 2;
        for (int r = tid / kTileU4; r < kCtaRows; r += (kThreads / kTileU4)) {
            const int n_row = n_base + r;
            const uint4 wv = (n_row < n_dim && k4_ok)
                ? w_base_u4[static_cast<size_t>(n_row) * static_cast<size_t>(k_u4) + static_cast<size_t>(ku_base + kk4)]
                : make_uint4(0u, 0u, 0u, 0u);
            s_w_dst[k_off * kTileStride + r] = static_cast<int32_t>(wv.x);
            s_w_dst[(k_off + 1) * kTileStride + r] = static_cast<int32_t>(wv.y);
            s_w_dst[(k_off + 2) * kTileStride + r] = static_cast<int32_t>(wv.z);
            s_w_dst[(k_off + 3) * kTileStride + r] = static_cast<int32_t>(wv.w);
            const uint4 xv = (r < batch_n && k4_ok)
                ? x_base_u4[static_cast<size_t>(s_toks[r]) * static_cast<size_t>(k_u4) + static_cast<size_t>(ku_base + kk4)]
                : make_uint4(0u, 0u, 0u, 0u);
            s_x_dst[k_off * kTileStride + r] = static_cast<int32_t>(xv.x);
            s_x_dst[(k_off + 1) * kTileStride + r] = static_cast<int32_t>(xv.y);
            s_x_dst[(k_off + 2) * kTileStride + r] = static_cast<int32_t>(xv.z);
            s_x_dst[(k_off + 3) * kTileStride + r] = static_cast<int32_t>(xv.w);
        }
    } else {
        for (int idx = tid; idx < kTileW * kCtaRows; idx += kThreads) {
            const int kk = idx >> 5;
            const int r = idx & 31;
            const int n_row = n_base + r;
            const bool k_ok = (kk < kw_lim);
            s_w_dst[kk * kTileStride + r] = (n_row < n_dim && k_ok)
                ? w_base_i32[static_cast<size_t>(n_row) * static_cast<size_t>(k_words) + static_cast<size_t>(k0 + kk)]
                : 0;
            s_x_dst[kk * kTileStride + r] = (r < batch_n && k_ok)
                ? x_base_i32[static_cast<size_t>(s_toks[r]) * static_cast<size_t>(k_words) + static_cast<size_t>(k0 + kk)]
                : 0;
        }
    }
}

__device__ __forceinline__ int moe_ring_load_slot_batch_warp(
    const int32_t* __restrict__ slot_to_ring,
    const float* __restrict__ scale_a,
    const float* __restrict__ route_weights,
    int r_slot, int ring_depth, int n_slots, int s0, int k_batch_s,
    uint32_t tk_div, int lane, int32_t* s_slots, int32_t* s_toks, float* s_sr,
    bool& out_oob, int& out_total_hits
) {
    int seen = 0;
    int out_n = 0;
    bool oob_seen = false;
    for (int base = 0; base < n_slots; base += 32) {
        const int q = base + lane;
        const bool q_ok = (q < n_slots);
        const int rq = q_ok ? slot_to_ring[q] : 0;
        const bool bad = q_ok && (rq < 0 || rq >= ring_depth || rq >= static_cast<int>(CG_RING_MAX_MOE_SLOTS));
        const bool match = q_ok && !bad && (rq == r_slot);
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) {
            oob_seen = true;
        }
        uint32_t mm = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0 && mm != 0u) {
            for (int bit = 0; bit < 32; ++bit) {
                if ((mm & (1u << static_cast<uint32_t>(bit))) != 0u) {
                    if (seen >= s0 && out_n < k_batch_s) {
                        const int qm = base + bit;
                        const int tok = static_cast<int>(moe_div_magic_u32(static_cast<uint32_t>(qm), tk_div));
                        s_slots[out_n] = qm;
                        s_toks[out_n] = tok;
                        s_sr[out_n] = scale_a[tok] * route_weights[qm];
                        ++out_n;
                    }
                    ++seen;
                }
            }
        }
    }
    if (lane == 0) {
        for (int b = out_n; b < k_batch_s; ++b) {
            s_slots[b] = 0;
            s_toks[b] = 0;
            s_sr[b] = 0.0f;
        }
    }
    out_oob = oob_seen;
    out_total_hits = seen;
    return out_n;
}

template <typename Policy>
__device__ __forceinline__ void moe_vram_ring_dp4a_slot(
    CgMoeVramRingDesc* __restrict__ ring_desc,
    const uint64_t* __restrict__ vram_mailbox,
    const int8_t* __restrict__ x_i8,
    const int8_t* __restrict__ w_ring_i8,
    const int32_t* __restrict__ slot_to_ring,
    const float* __restrict__ scale_a,
    const float* __restrict__ w_scales,
    const float* __restrict__ route_weights,
    // FP32_BOUNDARY(reason=host_boundary, proof=VRAM-ring MoE FP32 slot outputs [S, N] consumed by combine/host; 4*S*N bytes)
    float* __restrict__ out_slots,
    uint32_t* __restrict__ fault_out,
    int /*slot*/, int r_slot, int ring_depth, int n_slots, int top_k, int n_dim, int k_dim,
    uint64_t expected_seq, uint32_t poll_iters, int tid, int wid, int lane
) {
    // 1 CTA-row-group per ring slot (grid.y == ring_depth; 0 dead non-owner CTAs) + 32x32 1-stage
    // register-blocked dp4a tile (16x8 threads, 2x4 outputs/thread): 0 SHFL, 0 BC, 8 CTA/SM.
    constexpr int kCtaRows = 32;
    constexpr int kBatchS = 32;
    constexpr int kTileW = 32;
    constexpr int kTileStride = kCtaRows + 1;
    const int n_active_bx = (n_dim + kCtaRows - 1) >> 5;
    if (r_slot < 0 || r_slot >= ring_depth || r_slot >= static_cast<int>(CG_RING_MAX_MOE_SLOTS)) {
        return;
    }
    if (static_cast<int>(blockIdx.x) >= n_active_bx) {
        return;
    }

    const uint32_t tk_div = static_cast<uint32_t>(top_k > 0 ? top_k : 1);
    __shared__ int32_t s_ready_ok;
    __shared__ int32_t s_total_hits;
    __shared__ int32_t s_batch_n;
    __shared__ int32_t s_slots[kBatchS];
    __shared__ int32_t s_toks[kBatchS];
    __shared__ float s_sr[kBatchS];
    __shared__ int32_t s_w[kTileW * kTileStride];
    __shared__ int32_t s_x[kTileW * kTileStride];
    if (wid == 0) {
        // Single warp-parallel scan populates batch 0 (common case n_hit <= 32), OOB check, and total hits.
        bool oob_seen = false;
        int total_hits = 0;
        const int bn0 = moe_ring_load_slot_batch_warp(
            slot_to_ring, scale_a, route_weights, r_slot, ring_depth, n_slots, 0, kBatchS,
            tk_div, lane, s_slots, s_toks, s_sr, oob_seen, total_hits
        );
        if (lane == 0) {
            int32_t ok_flag = 0;
            if (oob_seen) {
                if (blockIdx.x == 0u && r_slot == 0 && fault_out != nullptr) {
                    fault_out[0] = static_cast<uint32_t>(CG_FAULT_OOB_SLOT);
                }
            } else if (total_hits > 0) {
                uint64_t ready_v = ring_ld_acq_gpu_u64(vram_mailbox + r_slot);
                if (ready_v < expected_seq) {
                    const uint32_t max_it = (poll_iters > 0u) ? poll_iters : 1u;
                    for (uint32_t sp = 0u; sp < max_it && ready_v < expected_seq; ++sp) {
                        ready_v = ring_ld_acq_gpu_u64(vram_mailbox + r_slot);
                    }
                }
                if (ready_v < expected_seq) {
                    if (blockIdx.x == 0u && fault_out != nullptr) {
                        fault_out[0] = static_cast<uint32_t>(CG_FAULT_WATCHDOG_TIMEOUT);
                    }
                } else {
                    ok_flag = 1;
                }
            }
            s_ready_ok = ok_flag;
            s_total_hits = (ok_flag != 0) ? total_hits : 0;
            s_batch_n = (ok_flag != 0) ? bn0 : 0;
        }
    }
    __syncthreads();

    const int n_base = static_cast<int>(blockIdx.x) * kCtaRows;
    const int k_words = k_dim >> 2;
    const int k_u4 = k_words >> 2;
    const bool vec16_ok = ((k_dim & 15) == 0)
        && (((reinterpret_cast<uintptr_t>(x_i8) | reinterpret_cast<uintptr_t>(w_ring_i8)) & 15u) == 0u);
    const int sc_stride_el = (n_dim + 7) & ~7;
    const size_t w_slot_words = static_cast<size_t>(r_slot) * static_cast<size_t>(n_dim) * static_cast<size_t>(k_words);
    const int32_t* w_base_i32 = reinterpret_cast<const int32_t*>(w_ring_i8) + w_slot_words;
    const int32_t* x_base_i32 = reinterpret_cast<const int32_t*>(x_i8);
    const uint4* w_base_u4 = reinterpret_cast<const uint4*>(w_base_i32);
    const uint4* x_base_u4 = reinterpret_cast<const uint4*>(x_i8);

    for (int s0 = 0; s0 < n_slots; s0 += kBatchS) {
        if (s0 > 0) {
            if (wid == 0 && s0 < s_total_hits) {
                bool oob_unused = false;
                int hits_unused = 0;
                const int bn = moe_ring_load_slot_batch_warp(
                    slot_to_ring, scale_a, route_weights, r_slot, ring_depth, n_slots, s0, kBatchS,
                    tk_div, lane, s_slots, s_toks, s_sr, oob_unused, hits_unused
                );
                if (lane == 0) {
                    s_batch_n = bn;
                }
            } else if (wid == 0 && lane == 0) {
                s_batch_n = 0;
            }
            __syncthreads();
        }
        const int batch_n = s_batch_n;
        for (int ct0 = 0; ct0 < 128; ct0 += static_cast<int>(Policy::kThreads)) {
            const int ct = ct0 + tid;
            const int tr_lo = (ct >> 3) & 15;
            const int tc_c = ct & 7;
            int32_t a00 = 0, a01 = 0, a02 = 0, a03 = 0;
            int32_t a10 = 0, a11 = 0, a12 = 0, a13 = 0;
            for (int k0 = 0; k0 < k_words; k0 += kTileW) {
                if (batch_n > 0) {
                    moe_ring_stage_tile<static_cast<int>(Policy::kThreads), kCtaRows, kTileW, kTileStride>(
                        w_base_u4, x_base_u4, w_base_i32, x_base_i32, s_toks, s_w, s_x,
                        n_base, n_dim, k_words, k_u4, k0, batch_n, vec16_ok, tid
                    );
                }
                __syncthreads();
                if (batch_n > 0 && ct < 128) {
#pragma unroll 8
                    for (int kk = 0; kk < kTileW; ++kk) {
                        const int w0 = s_w[kk * kTileStride + tr_lo];
                        const int w1 = s_w[kk * kTileStride + tr_lo + 16];
                        const int x0 = s_x[kk * kTileStride + tc_c * 4];
                        const int x1 = s_x[kk * kTileStride + tc_c * 4 + 1];
                        const int x2 = s_x[kk * kTileStride + tc_c * 4 + 2];
                        const int x3 = s_x[kk * kTileStride + tc_c * 4 + 3];
                        a00 = dp4a_s8(x0, w0, a00);
                        a01 = dp4a_s8(x1, w0, a01);
                        a02 = dp4a_s8(x2, w0, a02);
                        a03 = dp4a_s8(x3, w0, a03);
                        a10 = dp4a_s8(x0, w1, a10);
                        a11 = dp4a_s8(x1, w1, a11);
                        a12 = dp4a_s8(x2, w1, a12);
                        a13 = dp4a_s8(x3, w1, a13);
                    }
                }
                __syncthreads();
            }
            if (batch_n > 0 && ct < 128) {
                const int cb = tc_c * 4;
                s_w[cb * kTileStride + tr_lo] = a00;
                s_w[(cb + 1) * kTileStride + tr_lo] = a01;
                s_w[(cb + 2) * kTileStride + tr_lo] = a02;
                s_w[(cb + 3) * kTileStride + tr_lo] = a03;
                s_w[cb * kTileStride + tr_lo + 16] = a10;
                s_w[(cb + 1) * kTileStride + tr_lo + 16] = a11;
                s_w[(cb + 2) * kTileStride + tr_lo + 16] = a12;
                s_w[(cb + 3) * kTileStride + tr_lo + 16] = a13;
            }
            __syncthreads();
        }
        if (wid == 0 && batch_n > 0) {
            const int g_col = n_base + lane;
            const bool col_ok = (g_col < n_dim);
            const float ws = col_ok
                ? w_scales[static_cast<size_t>(r_slot) * static_cast<size_t>(sc_stride_el) + static_cast<size_t>(g_col)]
                : 0.0f;
            for (int bi = 0; bi < kBatchS; ++bi) {
                if (bi < batch_n && col_ok) {
                    const int s_idx = s_slots[bi];
                    out_slots[static_cast<size_t>(s_idx) * static_cast<size_t>(n_dim) + static_cast<size_t>(g_col)] =
                        static_cast<float>(s_w[bi * kTileStride + lane]) * ws * s_sr[bi];
                }
            }
        }
        __syncthreads();
    }
    if (s_ready_ok != 0 && tid == 0) {
        __threadfence();
        const uint32_t prev = atomicAdd(&ring_desc->slot_done_ctr[r_slot], 1u);
        if (prev + 1u == static_cast<uint32_t>(n_active_bx)) {
            atomicExch(&ring_desc->slot_done_ctr[r_slot], 0u);
            __threadfence_system();
            ring_st_rel_sys_u64(&ring_desc->slots[r_slot].consumed_seq, expected_seq);
        }
    }
}
// @section:end moe_vram_ring_stream

}  // namespace gpu_triage_cg
