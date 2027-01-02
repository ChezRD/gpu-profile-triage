#ifndef CG_RING_ABI_H
#define CG_RING_ABI_H

/* Auto-generated portable C11 / C++20 POD ABI for lock-free CPU<->GPU rings & MoE VRAM streaming.
 * Zero CUDA runtime types, zero arch-conditional preprocessor guards; safe for Rust FFI, Python ctypes, C11, C++20, and NVCC.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define CG_ALIGN64 alignas(64)
#define CG_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#include <stdalign.h>
#define CG_ALIGN64 _Alignas(64)
#define CG_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#define CG_RING_ABI_VERSION 1u
#define CG_RING_MAX_MOE_SLOTS 8u
#define CG_RING_MAX_DRAFT_TOKENS 8u

typedef enum CgRingCmdKind {
    CG_CMD_NOP = 0,
    CG_CMD_INFER_DECODE = 1,
    CG_CMD_INFER_PREFILL = 2,
    CG_CMD_SPEC_VERIFY = 3,
    CG_CMD_TRAIN_STEP = 4,
    CG_CMD_MOE_SLOT_READY = 5,
    CG_CMD_CANCEL_SEQ = 6,
    CG_CMD_INDEXED_PREFILL = 7,
    CG_CMD_KV_PREFETCH_PAGES = 8,
    CG_CMD_KV_EVICT_PAGES = 9,
    CG_CMD_RESET_FAULT = 10,
    CG_CMD_SHUTDOWN = 255
} CgRingCmdKind;

typedef enum CgRingStatus {
    CG_STATUS_OK = 0,
    CG_STATUS_EOS = 1,
    CG_STATUS_CANCELLED = 2,
    CG_STATUS_NEED_PAGES = 3,
    CG_STATUS_ROLLBACK_KV = 4,
    CG_STATUS_FAULT = 5
} CgRingStatus;

typedef enum CgRingGpuState {
    CG_GPU_IDLE = 0,
    CG_GPU_RUNNING = 1,
    CG_GPU_PARKED = 2,
    CG_GPU_FAULT = 3
} CgRingGpuState;

typedef enum CgRingFaultCode {
    CG_FAULT_NONE = 0,
    CG_FAULT_NAN_GRAD = 1,
    CG_FAULT_INF_LOGIT = 2,
    CG_FAULT_OOB_SLOT = 3,
    CG_FAULT_IDLE_PARK = 4,
    CG_FAULT_WATCHDOG_TIMEOUT = 5
} CgRingFaultCode;

typedef enum CgTelemetryFlags {
    CG_TELEM_OFF = 0u,           /* 0 = strict zero-cost OFF (0 writes, 0 atomics, 0 graph edits) */
    CG_TELEM_STEP_TIMING = 1u << 0,
    CG_TELEM_MOE_EXPERTS = 1u << 1,
    CG_TELEM_KV_STATS = 1u << 2,
    CG_TELEM_TRAIN_HEALTH = 1u << 3,
    CG_TELEM_FAULT_TRACE = 1u << 4
} CgTelemetryFlags;

/* Two isolated 64-byte cachelines prevent PCIe/coherency false sharing between host and GPU.
 * Memory ordering:
 *   CPU writes payload -> release store `in_head`  ; GPU does `ld.acquire.sys` on `in_head`.
 *   GPU writes resp    -> `__threadfence_system()` -> `st.release.sys` on `in_tail` / `out_head`;
 *   CPU reads `out_head` with acquire semantics before reading `CgRingRespSlot`.
 *   Telemetry: when `telemetry_mask == 0`, device kernels skip all telemetry writes (zero overhead).
 */
typedef struct CgHostGpuRingHeader {
    /* Cacheline 0 (bytes 0..63): CPU-owned producer/control fields */
    CG_ALIGN64 uint32_t abi_version;
    uint32_t capacity_mask;      /* power-of-two ring capacity minus 1 */
    uint64_t in_head;            /* monotonic count of commands published by CPU */
    uint64_t out_tail;           /* monotonic count of responses consumed by CPU */
    uint32_t stop_flag;          /* non-zero requests clean WHILE loop exit */
    uint32_t mode_flags;         /* bit0=training, bit1=speculative, bit2=moe_ring */
    uint32_t idle_park_us;       /* microseconds idle before graph parks itself (0=never) */
    uint32_t telemetry_mask;     /* CgTelemetryFlags bitmask (0 = zero-cost OFF) */
    uint32_t telemetry_cap_mask; /* power-of-two lossy telemetry ring capacity minus 1 */
    uint32_t reserved_cpu[5];

    /* Cacheline 1 (bytes 64..127): GPU-owned consumer/status fields */
    CG_ALIGN64 uint64_t in_tail; /* monotonic count of commands consumed by GPU */
    uint64_t out_head;           /* monotonic count of responses published by GPU */
    int32_t  active_m;           /* live active-row count directly consumable as `*d_m_ptr` */
    uint32_t gpu_state;          /* CgRingGpuState */
    uint32_t fault_code;         /* CgRingFaultCode (0=ok, non-zero=watchdog/NaN fault) */
    uint32_t reserved_pad;
    uint64_t completed_steps;    /* total executed graph body iterations */
    uint64_t telemetry_head;     /* monotonic count of published lossy CgTelemetryEvent records */
    uint32_t reserved_gpu[4];
} CgHostGpuRingHeader;

/* 64-byte CPU -> GPU command slot (unified across inference decode/prefill/verify and training steps). */
typedef struct CgRingCmdSlot {
    CG_ALIGN64 uint64_t seq_id;
    uint32_t cmd_kind;           /* CgRingCmdKind */
    uint32_t flags;
    int32_t  active_m;           /* token/row count for this step */
    int32_t  batch_id;
    int32_t  token_id;           /* decode input token or prompt slot handle */
    int32_t  seq_pos;            /* KV sequence position */
    uint32_t kv_page_base;       /* starting page index in paged_4k KV table */
    uint32_t rng_seed;           /* Philox PRNG seed for GPU sampling / SR */
    uint32_t batch_slot_idx;     /* training batch buffer slot index */
    uint32_t grad_accum_steps;   /* training gradient accumulation steps */
    float    lr_f32;             /* optimizer learning rate for CG_CMD_TRAIN_STEP */
    float    wd_f32;             /* optimizer weight decay for CG_CMD_TRAIN_STEP */
    uint64_t payload_offset;     /* byte offset into auxiliary pinned/VRAM payload buffer */
} CgRingCmdSlot;

/* 64-byte GPU -> CPU response slot (returns sampled/draft tokens or training loss/grad metrics). */
typedef struct CgRingRespSlot {
    CG_ALIGN64 uint64_t seq_id;
    int32_t  out_token_id;       /* sampled next token (inference) */
    uint16_t status;             /* 0=ok, non-zero=error/stop */
    uint16_t accept_len;         /* accepted draft token count (speculative verify) */
    float    logprob_f32;        /* top/sampled log-probability */
    float    loss_f32;           /* step loss (training) */
    float    grad_norm_f32;      /* global L2 grad norm (training) */
    float    scale_heal_alpha;   /* online row-scale heal factor (quantized training/refit) */
    int32_t  draft_tokens[CG_RING_MAX_DRAFT_TOKENS]; /* up to 8 speculative draft token IDs */
} CgRingRespSlot;

/* 64-byte lossy telemetry & watchdog event (MoE expert activations for GUI, step timing, train health). */
typedef struct CgTelemetryEvent {
    CG_ALIGN64 uint64_t globaltimer_ns; /* PTX %%globaltimer snapshot */
    uint64_t step_id;
    uint16_t event_kind;         /* CgTelemetryFlags bit */
    uint16_t layer_id;
    uint16_t active_m;
    uint16_t top_k_or_fault;     /* top_k for MOE_EXPERTS, or CgRingFaultCode for FAULT_TRACE */
    float    metric_a;           /* e.g. step_us / loss_f32 */
    float    metric_b;           /* e.g. grad_norm_f32 / kv_hit_ratio */
    uint16_t expert_ids[8];      /* active MoE expert IDs for live GUI visualization */
    uint16_t expert_loads[8];    /* per-expert token counts in this step/layer */
} CgTelemetryEvent;

/* 64-byte lock-free VRAM/pinned-host MoE expert streaming slot (0 cudaEvent_t handles in ABI).
 * DMA ordering protocol (zero PCIe/DMA races):
 *   - VRAM ring path: `dma_stream` runs `cudaMemcpyAsync(dev_*_ptr, host_pinned_*_ptr, bytes, H2D)`
 *     followed on the SAME stream by `cuStreamWriteValue64(dma_stream, &vram_mailbox[slot], next_seq)`
 *     (or FIFO 8-byte H2D write); compute graph polls VRAM mailbox via `ld.acquire.gpu.global.u64`
 *     and publishes slot completion via `st.release.sys.global.u64` to mapped `consumed_seq`.
 *   - Zero-copy pinned path: CPU writes pinned buffer (`cudaHostAllocMapped|Portable`), fence(release),
 *     increments `ready_seq`; GPU reads via `LDG.E.EF` after `ld.acquire.sys`.
 */
typedef struct CgMoeVramRingSlot {
    CG_ALIGN64 uint64_t dev_hi_ptr; /* VRAM device pointer for hi/gate+up plane */
    uint64_t dev_lo_ptr;         /* VRAM device pointer for lo/down plane */
    uint64_t host_pinned_hi_ptr; /* optional mapped pinned-host ptr for zero-copy LDG.E.EF */
    uint64_t host_pinned_lo_ptr;
    uint32_t expert_id;
    uint32_t layer_id;
    uint32_t hi_bytes;
    uint32_t lo_bytes;
    uint64_t ready_seq;          /* DMA/CPU release-increments when expert payload is resident */
    uint64_t consumed_seq;       /* GPU release-increments when MoE GEMM finishes reading slot */
} CgMoeVramRingSlot;

typedef struct CgMoeVramRingDesc {
    CG_ALIGN64 uint32_t abi_version;
    uint32_t depth;              /* active slot count in [2, CG_RING_MAX_MOE_SLOTS] */
    uint32_t flags;              /* bit0=zero_copy_pinned, bit1=split_plane, bit2=vram_mailbox */
    uint32_t reserved_pad;
    uint64_t vram_mailbox_dev_ptr; /* device ptr to uint64_t ready_seq[depth] VRAM mailbox */
    uint32_t slot_done_ctr[CG_RING_MAX_MOE_SLOTS]; /* per-ring-slot multi-CTA completion counter */
    uint32_t reserved[2];
    CgMoeVramRingSlot slots[CG_RING_MAX_MOE_SLOTS];
} CgMoeVramRingDesc;

/* 64-byte 4 KiB-aligned KV-page offload/prefetch slot (layer-first & page-first coalescing + indexed prefill). */
typedef struct CgKvPageXferSlot {
    CG_ALIGN64 uint64_t dev_page_ptr;    /* 4 KiB-aligned VRAM KV page base pointer */
    uint64_t host_pinned_ptr;            /* 4 KiB-aligned pinned RAM / O_DIRECT staging pointer */
    uint32_t seq_id;
    uint32_t logical_page_idx;           /* starting logical KV page index */
    uint16_t layer_id;
    uint16_t kv_codec_id;                /* canonical KV codec enum index (k4v2..q8, primary k5v5) */
    uint16_t direction;                  /* 0=H2D_PREFETCH, 1=D2H_EVICT */
    uint16_t n_pages;                    /* coalesced contiguous page count */
    uint32_t page_bytes;                 /* bytes per page (multiple of 4096 B) */
    uint32_t flags;                      /* bit0=layer_first, bit1=page_first, bit2=indexed_prefill */
    uint64_t ready_seq;                  /* DMA/GPU release counter via VRAM mailbox */
    uint64_t consumed_seq;               /* consumer release counter (0 cudaEventSynchronize) */
    uint64_t reserved;
} CgKvPageXferSlot;

/* 64-byte pre-capture workspace sizing summary (allocate once before CUDA Graph capture; 0 cudaMalloc in hot loop). */
typedef struct CgWorkspaceReq {
    CG_ALIGN64 uint64_t split_k_bytes;
    uint64_t split_kv_bytes;
    uint64_t moe_scratch_bytes;
    uint64_t ring_total_bytes;
    uint64_t telem_ring_bytes;
    uint64_t total_aligned_bytes;
    uint32_t align_bytes;
    uint32_t reserved[3];
} CgWorkspaceReq;

CG_STATIC_ASSERT(sizeof(CgHostGpuRingHeader) == 128u, "CgHostGpuRingHeader must be exactly 2 cachelines (128 B)");
CG_STATIC_ASSERT(offsetof(CgHostGpuRingHeader, in_tail) == 64u, "GPU-owned fields must start at cacheline 1 (offset 64)");
CG_STATIC_ASSERT(sizeof(CgRingCmdSlot) == 64u, "CgRingCmdSlot must be 64 B");
CG_STATIC_ASSERT(sizeof(CgRingRespSlot) == 64u, "CgRingRespSlot must be 64 B");
CG_STATIC_ASSERT(sizeof(CgTelemetryEvent) == 64u, "CgTelemetryEvent must be 64 B");
CG_STATIC_ASSERT(sizeof(CgMoeVramRingSlot) == 64u, "CgMoeVramRingSlot must be 64 B");
CG_STATIC_ASSERT(sizeof(CgMoeVramRingDesc) == 64u + 64u * CG_RING_MAX_MOE_SLOTS, "CgMoeVramRingDesc size mismatch");
CG_STATIC_ASSERT(sizeof(CgKvPageXferSlot) == 64u, "CgKvPageXferSlot must be 64 B");
CG_STATIC_ASSERT(sizeof(CgWorkspaceReq) == 64u, "CgWorkspaceReq must be 64 B");

#undef CG_ALIGN64
#undef CG_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif /* CG_RING_ABI_H */
