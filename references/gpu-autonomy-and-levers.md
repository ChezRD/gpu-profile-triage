# GPU-Autonomous Execution, SMEM Residency & Cross-Model Optimization Levers

Mandatory architectural lever checklist when closing gaps found by `gpu_diag.py`. Apply **system/dataflow levers first** (GPU autonomy, zero materialization, memory hierarchy), then micro-tune individual kernels.

---

## 1. Zero-CPU-in-the-Loop & Full GPU Autonomy (`0 H2D`, `0..1 D2H`, `<= 1% GPU IDLE`)

Goal: **1 launch for the entire decode generation** (or a persistent device loop) so the CPU never sits on the critical path between tokens or layers.

| Mechanism | When to Use | Exact Bare-Metal Pattern | Anti-Pattern to Eliminate |
|---|---|---|---|
| **CUDA Graph Conditional Nodes (`CUDA 12.4+`)** | Static-topology decode, adaptive speculative loops, tree verify | Outer decode `cudaGraphNodeTypeConditional` (`WHILE`) + inner draft `WHILE` + `IF`/`SWITCH` (e.g., dual verifier `M<=16` vs `M<=24`), or a single graph reading runtime `*d_m_ptr` to avoid `SWITCH` overhead. **1 `cudaGraphLaunch` per generation.** Use CUDA 13 `cudaLaunchAttributeDeviceUpdatableKernelNode` for GPU-side param/grid/enable mutation (`sm_89+`). Size a clean boundary ladder (2–3 mega-graphs) rather than blindly forcing one `~20K`-child graph. Note: `BatchMemOpNode` & `HostNode` fail `cuGraphInstantiate` (`CUDA_ERROR_INVALID_VALUE`) inside `WHILE`/`IF`/`DeviceLaunch` bodies. | Per-step host `cudaGraphLaunch`, `cudaMemcpy` D2H after each token, 7-way `SWITCH` adding `~1.5 ms/round` idle, un-warmed sliding-window first-touch ladders |
| **GPU Command-Processor Mailboxes (`cuStreamWriteValue/WaitValue` & `HostFunc_v2 SPINWAIT`)** | Decoupled GPU↔CPU MoE VRAM staging rings, cold-expert offload, and I/O handoffs where CPU workers must stay detached from CUDA | Use Driver API Stream MemOps v2 (`cuStreamWriteValue{32,64}` + `cuStreamWaitValue{32,64}` + `CU_STREAM_MEM_OP_ATOMIC_REDUCTION`) on `cudaHostAllocMapped`/`cuMemHostRegister` (**`2.99 µs/rt`** pure doorbell, **`3.13 µs/rt`** top-level Graph `BatchMemOpNode`, **`6.14–7.24 µs/rt`** w/ payload verify, `0` SM threads, `0` events, `0` stale L2 on `sm_89`, `0.995×` IMMA, works with `EnableStreamMemOPs=0`). For `0%`-spin sleeping CPU workers, trigger `futex_wake` via **`cuLaunchHostFunc_v2(..., CU_HOST_TASK_SPINWAIT)`** on a side notify stream (`2.69 µs/pair`, `18.64 µs/rt`, `0.3%` idle CPU). | Attaching CPU MoE/prefetch threads to CUDA (`cudaEventSynchronize`), burning persistent SM CTAs just to wait on CPU, legacy `cudaLaunchHostFunc` v1 (`30.61 µs` + affinity starvation), `usleep` polling |
| **Pre-Stage Across Mandatory Drains & Armed-Slot Hoist** | Unavoidable device->host safety drain (`.item()`/sync) or loop-invariant tables inside a captured graph | Move host work **BEFORE** the drain so it hides behind the running GPU kernel (post-drain ops pay `2–4×` + `~16–17 µs` re-entry — **launch position beats launch count**). Arm fixed-address slots unconditionally before capture and key lookups (`AdaLN`/`AdaRMS` modulation, RoPE/sinusoid tables) on an observed value (`t`), never a step counter. | Placing eager prep/branching after `.item()`, rebuilding constant freq/modulation tables per call, capturing against zeroed dummy slots |
| **Persistent Kernel / Device Task Ring & Retirement Overlap** | Dynamic MoE routing, ragged batching, cross-layer fusion, continuous serving without host stalls | Launch persistent CTAs (`1..K` CTAs/SM) polling a device-resident lock-free task ring (`head`/`tail` via `cuda::atomic` acquire/release), OR overlap previous-step host retirement with next-step graph execution using on-device argmax feedback (`3.73 -> 0.31 ms/step`). Stream tokens via pinned mapped ring (`cudaHostAllocMapped` + `__threadfence_system()`) or native async queue, **never** per-step `cudaStreamSynchronize`. | Host-driven per-layer launch storms, `cudaStreamSynchronize` / `cudaEventSynchronize` between stages, thread-pool per-token SSE hops, `cudaMalloc`/`cudaFree` or un-defragged VRAM causing PCIe host-spill |
| **Device-Side Sampling & Control Plane** | Any model with large vocab (`64K–256K`) or speculative drafting | Keep `argmax`, `top-k` + LSE, confidence cutoff (`top1_prob < tau`), 1024-bin histogram sampling, **certified `Q8` quantized screen + exact recheck** (~1 survivor, `2×` faster exact `lm_head`), SpecTree expand/accept/commit, and `SuffixCache` / N-gram lookup **100% on GPU**. Only stream final token IDs (`4 B/tok`) or 1 D2H at end of sequence. | Copying `157K–248K` logits D2H (`~0.8 ms/tok`), CPU tree expand/accept causing `285× D2H + 1136× H2D` |
| **Non-Mutating Deferred State Rollback** | Speculative decode on hybrid SSM / GDN / KDA / Conv1D models | Draft/verify kernels read committed `state` **read-only** (`2×` less DRAM, `0` writes) or retain **per-row speculative state** from verify forward (`state_tmp`) so partial accept commits directly without re-running kept rows (~38% of round time) or replays only `0..a-1` in registers/SMEM every `N` tokens. | `160+ MB` D2D state snapshots per round, overwriting committed state so rollback re-runs every kept row, host-triggered rollback copies |

---

## 2. Zero Intermediate Materialization & Maximum SMEM / Register Residency

Every intermediate tensor written to global DRAM (`half*`/`float*`) and read back by the next kernel burns `2×` memory bandwidth and adds a launch boundary. Enforce **0 mutable FP32/FP16 intermediate buffers** (`gpu_diag.py audit --strict-int` + `check-coverage` pure-INT gate) using concrete integer math, constants, and bitwise tricks:

| FP32/FP16 Anti-Pattern | Pure-INT Replacement (Math / Constants / Bitwise Ops) |
|---|---|
| FP32-precision GEMM / Attention / GDN (`FFMA` / `HMMA` fallback) | **FP32 Ozaki-2 (`3×IMMA.S8`), Ozaki-3 (`6×IMMA.S8`), or CRT moduli (`{251, 241, 239, ...}`)** on `IMMA.16832.S8`: extract shared block exponent `(__float_as_uint(x)>>23)&0xFF` + split IEEE-754 mantissa into `int8` slices -> 100% integer Tensor Core compute (`>=75%` Ada IMMA ceiling), full FP32/FP64 accuracy, 0 FP32 `FFMA` loops |
| `float*` / `half*` residual stream (`d_h`, `d_res`) | `int32_t d_h[M,H]` + `int8_t d_h_shift[M]` per-token block-exponent `s`; exact power-of-2 IEEE-754 scale via bit-cast `((127 + s) << 23u)` -> 22–26b range, 100% associative `IADD`, 0 FP DRAM |
| `half*` / `float*` GEMM / FFN / QKV output | Fuse from `int32` TC accumulators in XOR-swizzled SMEM -> clamp `[-127,127]` + pack 4×`int8` into `uint32_t` via `sm_80+` `cvt.pack.sat.s8.s32.b32` (`2× F2IP.S8.F32.NTZ`, `0 PRMT`) or `prmt.b32`/`__byte_perm` (`sm_75`) + `REDUX.MAX` (`__reduce_max_sync`) warp absmax + E8M0/shift scale |
| `SiLU` / `exp` / `pow2` materialized in FP32 | `SiLU(x) = 0.5f * x * (1.0f + tanh.approx(0.5f * x))` (`~3` SASS ops vs `~60` IEEE) or 256-entry `__shared__ int16_t` LUT; `exp2(x)` via Schraudolph bit-cast `(int32_t)(x * 12102203.0f) + 1064866805`; exact `2^k` via `((127 + k) << 23u)` |
| `RMSNorm` + `FWHT` + quant via FP32 temp | Fuse `RMSNorm + FWHT + INT8/INT4 quant` in 1 SMEM/register pass: keep in-register FWHT butterfly (`a'=a+b, b'=a-b`) in native `float` `FADD` (`1.21c` vs `1.29c` `int32`, `+6.7%` faster & 0 overflow) when input is already FP32, or `int32` if avoiding `I2FP`; compute `inv_rms` in registers -> quantize via magic-bias `+12582912.0f` + `cvt.pack.sat.s8` (`2.08×` faster than scalar `F2I`!) directly to `int8` DRAM |
| Smuggling `float` bits into `int32_t*` (`__float_as_int`) | **STRICTLY FORBIDDEN (`FP_BITCAST_STORAGE_SMUGGLING`):** `0`-diff identical SASS, `4 B/elem` (`0 B` saved), `64.5×` slower on `atomicCAS` vs `atomicAdd(float*)`. Either compress to `1 B` `int8_t`/`int4` (`4.4–6.5×` DRAM, `5.3×` SMEM) OR declare honest `float*` (`d_part_ml`/`d_lse`/`d_loss`/`d_atomic_*` or `// FP32_BOUNDARY(...)`) |
| Packed sub-byte weight dequant to `half*` | Symmetric signed `W4A8`/`W2A4`: hardware `LDSM` unpack (`ldmatrix.m8n16.s8.s4` on `sm_90a+`, pre-audit-gated `0x83b` patch on `sm_75..sm_89`: `146.9T` `W4A8`, `250.4T` `W2A4`); `kScaleK=32`: per-channel `int16 IMAD` (`row_max/512`, `0` K-loop `I2FP/FFMA`); `MXFP4` (`row_e8m0_spread<=3`): shifted-table `PRMT` (`kScaleK=0`, `101.2T`); generic/asymmetric `1..7b`: borrow-free SWAR `(lop3_and_or(v, m1, m2) - zp) ^ m2` directly into `IMMA`/`OMMA E0M3`/`dp4a`/`BMMA` |
| `[M, Vocab]` `float*` logits / `lm_head` | In-register `int32` dot argmax + warp XOR butterfly (`xor 1,2,4,8,16`) -> write ONLY `int32_t token_id` (optional certified `Q8` screen + exact survivor recheck) |
| `half*` / `float*` KV cache or GDN/SSM state | 1-copy `INT32` fixed-point or `Ozaki-2` (`int8` hi/lo slices -> `3×IMMA.S8`) for state; packed `uint32_t` `K5V5` (`hi4`+`lo1`) / `Q8_0` + `BMMA.168256.XOR.POPC` 1-bit KV pre-filter |

### 2a. Silicon-Calibrated SASS Pipe-Cycle Budget (`sm_89 @ 2535 MHz`)

Zero FP materialization in **2D global/SMEM buffers** and **matrix inner loops** (`IMMA`/`dp4a`/`BMMA`) is mandatory because `IMMA.S8` (`174.7T`) / `IMMA.S4` (`349.4T`) beat `HMMA.F32` (`43.5T`) by `4–8×` and `1 B` `int8` beats `4 B` `float`/`int32` by `4.4–6.5×` DRAM & `5.3×` SMEM occupancy. For **in-register 1D scalar math**, do **NOT** chase lower static `FP%` blindly (`gpu_diag.py audit --binary` -> `sass_pipe_audit`):

| SASS Instruction Class | Measured (`sm_89 @ 2535 MHz`) | Cycles / Warp | Silicon Rule |
|---|---:|---:|---|
| `FFMA` / `FMUL` / `FADD` | `18.71 TFLOPS` (`1.18–1.28c`) | **`1.0 cyc`** | **Fastest scalar pipe on consumer GPUs.** Keep 1D scalar math, FWHT butterflies, and `50/50` FP32+INT32 dual-issue (`1.25c/op`) in native FP32 |
| `IADD3` / `LOP3` / `SHF` / `PRMT` / 32-bit `IMAD` / `FMNMX` / `IMNMX` | `10.80 TOPS` (`2.04–2.09c`) | **`2.0 cyc`** | Note `FMNMX` = `IMNMX` = `2.0c`! Mixing `50% FFMA + 50% IMAD` dual-issues at `1.25c/op` on `sm_86`/`sm_89`. Replace `/3` `IMAD.HI` with `(x * 171) >> 9` |
| `I2FP` / `F2IP` (packed/pipe conv) | `5062 Gops/s` (`2.18c`) | **`2.0 cyc`** | Keep integer pre-adds in `int32` before a single `I2FP`; prefer `I2FP`/`F2IP` over scalar `I2F`/`F2I` |
| `IMAD.WIDE` / `IMAD.HI` (`int64` Q16 / Q31 `__mulhi`) | `2.24–5.37 TOPS` (`3.5–8.4×` slower!) | **`4.0 cyc`** | **ANTI-TRAP (+10–12 regs):** never replace 1D `FFMA` scaling with `int64` Q16 (`2.24T`) or `__mulhi` (`5.37T`) |
| **Scalar `F2I` / `I2F` (`VQ_MUFU`)** & `MUFU` (SFU) | **`1371 Gops/s` (`8.05c` exact!)** | **`8.0 cyc`** | **CRITICAL:** scalar `F2I` (`__float2int_rn`) costs **`8.0c`** on `VQ_MUFU` (same as `MUFU`!). Replace float->int8 quant with magic-bias `fmaf(x, s, 12582912.0f)` + `cvt.pack.sat.s8` (**`2.08×` faster**, `-8` regs, `0 F2I`!). Lower SiLU to `tanh.approx.f32` (`+86.8%`); offload saturated `MUFU.RCP`/`RSQ`/`EX2`; never add `BAR.SYNC` to save `<= 4` `MUFU` |

**Accept an in-register scalar `FP32 -> INT` rewrite only if:**
$$\Delta C = 1.0 \cdot \Delta N_{\text{FFMA/FADD}} + 2.0 \cdot \Delta N_{\text{INT32/FMNMX/I2FP}} + 4.0 \cdot \Delta N_{\text{IMAD.WIDE/HI}} + 8.0 \cdot \Delta N_{\text{F2I/MUFU}} < 0$$
(or if it drops registers across an occupancy cliff or truly reduces DRAM/SMEM bytes per element).

### 2b. SMEM Bank-Conflict & Element-Width Discipline (`32 banks × 4 B = 128 B/cycle`)

| SMEM Layout / Access | Bank Behavior & Alignment | Verdict & Mandatory Replacement |
|---|---|---|
| `__shared__ int32_t sm[N]` + `__float_as_int` | Exact same `4 B/elem`, `64 KiB` (`1 CTA/SM`), `0` bank difference vs `float` | **FORBIDDEN (`FP_BITCAST_STORAGE_SMUGGLING`).** Compress to `int8`/`int16` or declare honest `__shared__ float` + `OZAKI_FP32_BOUNDARY` |
| `__shared__ int8_t sm[R][C]` read byte-wise (`LDS.S8`/`STS.U8`) | `1/4` SMEM BW (`32 B/clk`) + sub-word bank conflicts (`BAN-11`) | **WARN/FAIL (`AUDIT_SMEM_BYTE_WIDE_ACCESS`, `EXIT 2`).** Pack `4× int8` (`uint32_t`, `LDS.32` + `PRMT`/`__dp4a`) or `16× int8` (`uint4`/`LDSM.x4`, `LDS.128`) |
| Unswizzled 2D pow2-128B tile (`float[32][32]`, `int32[32][32]`, `float4[32][8]`) column-indexed by `tid`/`lane` | `row_bytes % 128 == 0` -> **32-way** (`LDS.32`) or **8-way** (`LDS.128`) bank conflict | **FAIL (`SMEM_BANK_CONFLICT_UNSWIZZLED`).** Fix: `+4 B` pad (`[32][33]`) for `LDS.32`, **`+16 B` pad (`float4[32][9]`)** for `LDS.128`/`cp.async` (never `+4 B` on `16 B` vectors!), or **XOR swizzle** (`col ^ row` for `LDS.32`, `col16 ^ (row & 7)` for `128 B` `LDS.128` -> `0` BC, `0 B` pad, `16 B`-aligned) |
| Warp-uniform row (`sm[warp][lane]`, `rows <= 8`) or `FlatK16B` (`[K_bytes/16, N, 16B]`) | `lane` hits 32 distinct banks (`0` conflicts) | **WIN (`0` BC).** Always verify non-trivial 2D SMEM tiles via `gpu_diag.py faial --mode bc --strict-cost` + `gpu_diag.py sass-conflicts` |

Key execution rules (keep data in **registers → SMEM → L2**):

1. **Fuse Epilogues Directly from `int32` Tensor-Core Accumulators (`0` `fp16out` / `half*`):**
   - `FFN gate+up -> SiLU/GeLU(gate) * up -> quantize int8/int4` inside SMEM (with XOR swizzle `0` bank conflicts) -> `4×` less DRAM than `half*` intermediate. **Lower value epilogues cleanly:** IEEE `x/(1+exp(-x))` lowers to `~60` SASS ops, whereas the `tanh.approx` identity lowers to `~3` ops.
   - `down / o_proj / ssm_out -> coalesced SMEM transpose -> residual += out` directly into residual stream (`float*` or fixed-point `int32_t*` with `FP64`/`Ozaki-2` parity test) -> `0` temporary `d_res_h`.
   - `QKV projection -> per-group int8 + scale` directly into `conv1d` / `attn_prep`.
   - `lm_head -> in-register FP32 argmax / top-k + LSE -> block reduce` (or certified 4-bit `hi4` `IMMA` bit-plane screen + 8-group upward-rounded FP16 Cauchy-Schwarz + 1-warp Seed-Best exact pass -> `0.01%` survivors, `1.76×–1.79×` faster, `0` false negatives) -> `0` materialized `[M, Vocab]` logits tensor (`30–40×` less DRAM).
   - **Producer-grid & exactness discipline:** Fuse row-local glue on the **producer's grid** (grid-shrinking prologue folds regress); price fusion by the **producer's grid size** (dependent dispatch boundaries grow `0.7 -> 7.6 µs` with grid size). For bit-exact fusions, copy exact reference thread mapping, fold order, and FP contraction mode (scan PTX for `f32x2` `FFMA` re-fusion).
2. **Fuse Pre-Ops & Normalization in 1 SMEM Pass:**
   - `RMSNorm + Hadamard/FWHT + Activation Quant (INT8/INT4)` in a single pass over SMEM/registers (`0` global round-trip between norm, rotation, and quant).
   - `Conv1D + SiLU + L2-Norm + RoPE + Quantized KV Store` fused in one kernel; use explicit aligned struct/union `LDG.128` / `LDG.256` loads in standalone norms/activations so `ptxas` never scalarizes.
   - Note: avoid asymmetric fusion across multi-GPU stage boundaries if `1-ULP` bit-exactness across GPU counts is required.
3. **Keep Recurrent State & KV Compact in SMEM / L2:**
   - Compress GDN/SSM/KDA recurrent state into 1-copy `INT32` fixed-point or 1-copy `Ozaki-2` (`2×` smaller than FP32 -> fits L2, cuts commit traffic `2.5×`).
   - Store KV quantized (`K5V5 hi4/lo1`, `K4V4`, `FP8 E4M3 + per-row FP32 scale`, or `Q8_0`; `0 FP16 KV` except sparse-MLA hybrids where KV is `< 150 MiB` and offers `0%` speed gain). Unpack KV to L2 once per layer in prefill and load into swizzled SMEM via `cp.async.ca.16`.
4. **SMEM Discipline (Zero Bank Conflicts, Zero Spills, Static Coalescing Proofs):**
   - For resident quantized GEMM/GEMV weights (`W8A8`/`W4A8`/`W2A4`/`FP8`/`FP4`), prefer flat **`[K_bytes/16, N, 16 B]` (`FlatK16B`)**: linear SMEM `offset = ks * BN + row` gives mathematically **`0` weight bank conflicts** across ALL `(BM, BN, BK, STAGES, WARPS)` with **zero weight swizzle/padding** while serving BOTH `M=1` coalesced `dp4a` `WarpGemv` (`87.8%` peak) AND batched `IMMA` (`150.49 TOPS` on `sm_89`) from one buffer. Match activation `X`-tile XOR shifts strictly to row width (`32B -> r>>2`, `64B -> r>>1`, `128B -> r&7`), and prove 2D SMEM tiles conflict-free via `z3-layout` + `faial-cost --metric bc/ua`.
   - Keep `<= 16 B` LUTs in warp registers (`__shfl_sync` / inline PTX `prmt.b32` — **never** `__byte_perm` when relying on selector bit-3 sign-extension/zero-suppression, which strips bit 3 and corrupts `98.0%` of quads; 6-op `prmt.b32` + `lop3 0xf8` E2M1->`int8x4` hits `3,197 Gw/s`), `256`-entry LUTs in `__shared__ int32_t[256]` (preloaded once before K-loop, `0 BAR.SYNC` inside), never divergent `__constant__` LUTs; for `int8 -> fp16x2` boundaries use `__byte_perm(x ^ 0x80808080u, 0x64646464u)` + exact `__hsub2(1152)` + `__hmul2(scale)` (`1.96×` faster, `0 I2F` — never fuse into `HFMA2(bits, scale, -1152*scale)` which corrupts `256/256` values); for unaligned `34 B` `Q8_0` blocks avoid byte-wise `LDG.E.U8` loops (`2.18×` slower on L2-warm/batched loads vs planar `Q8_0P` `LDG.128` and `1.82×` slower vs aligned `u32+__funnelshift_r`); for multi-tile CTA FWHT (`kLanes > 32, kTiles < 16`), isolate tile syncs via named `bar.sync (tile+1), kLanes`.
   - Use multi-stage `cp.async` (`kStages >= 2`, guard `.L2::cache_hint` on `sm_90+` behind CUDA `>= 13.4` to avoid `ptxas` register misencoding; split bursts across sub-tiles so `mio_throttle <= 8%`), batch multi-key warp reductions on a shared XOR butterfly tree (`17` vs `40` shuffles for 8 keys), and never use runtime-indexed local arrays (`STACK == 0 B` always).

---

## 3. Universal Cross-Model Optimization Levers (Check Every Axis)

Systematically evaluate **all applicable axes** for the target model instead of guessing one:

| Axis | Dense Models (1B–70B) | MoE Models (Resident / Offload) | Hybrid SSM / GDN / MLA / Long Context |
|---|---|---|---|
| **Matrix Pipe** | `IMMA.16832.S8` primary; `IMMA.16864.S4.S4` (`W4A4`/`W1.58×A4`); `Ozaki-2` 1-copy `3×IMMA` on consumer GPUs (`R >= 3.0`); `WGMMA`/`tcgen05`/`OMMA.SF` on `sm_90a..120a`; concatenate sibling weights along `N` (raises bytes/launch bit-exactly); widen affine quant `BM 32->64` to double weight reuse | Resident: grouped Stream-K `IMMA` with `BM32`/`BM64` matched to expected `M` (never `BM128` padding or `BM16` re-reads), **tile-major dispatch** to dedup repeated experts in multi-row verify bit-exactly, single-kernel sorted combine; Cold RAM/NVMe: zero-copy `RawGguf` + `LDG.E.EF` + `dp4a`/cooperative `kTK=64` `uint4` SMEM unpack | Tensor Core `IMMA` for multi-query attention & chunkwise/tree-WY GDN (`Ozaki-2` / `INT32`); SIMT `dp4a` + Magic-Float strictly for `M=1` |
| **Memory & Cache** | Dynamic `LDG.E.EF` polarity (`tokens_per_expert <= block_m` dense, `<= block_m/2` MoE; **forbid `.EF`** when multi-tile reuse > 1); `FlatK16B` (`[K_bytes/16, N, 16B]`, `0` W-swizzle); closed-form L2 `raster_group_m` (`=1` if `W <= 0.7*L2`); size against **measured single-launch memcpy floor at same bytes/launch**, not datasheet peak | Fit `t = a + b*misses` (`cost-fit`); check routing skew (`exp(H)`): strong skew -> static profile, weak skew -> live cache; macro-block weight reuse (`4K–57K`) + inline D2D cache warm; `BigScratch` VRAM borrowing | `head-major` KV; **shared-CTA multi-row split-K decode** (1 warp/row, 1 K/V stream) + **shared-KV across causal prefill query tiles**; `1`-bit `BMMA.168256.XOR.POPC` (`p*q=1 < 8`) coarse KV pre-filter at `>= 16K–64K` (always run an **exact page-mass oracle** before writing sparse attention) |
| **Grid & Waves** | Batch independent rows into one grid; adaptive deterministic 2-stage `Split-K` / `Split-KV` (`0 ATOM/RED`) **strictly when `grid < sm_count` AND `K > 5120`** (for `M<=16, K<=5120`, 1-wave data-parallel beats Split-K; for `M=1..4` use `0 BAR.SYNC` `dp4a` warp-GEMV, not Stream-K MMA); keep kernel param structs tiny | Bound varlen/masked graph grids by known `num_real_tokens * topk` upper bound without D2H sync; avoid padding cliffs in grouped MoE; size `kTK` so all 256 threads unpack cooperatively | Split long sequences across CTAs to kill tail waves; fuse tiny `grid = B <= 8` norm/gate/FWHT kernels or widen grid across hidden dims; context-bucket decode graphs (`B < 64`) |
| **Speculation & Head** | Dynamic tree (`M<=16`/`M<=24` dual graphs) + GPU `SuffixCache` + small same-family GPU drafter + **draft-only `Q4` shared head** + **certified `Q8` screen** for exact `lm_head` argmax; verify bit-exact `M=1` per-row identity & check `draft_vocab` ceiling across `4K/16K/64K` | Price draft depth by `Δcycle` per added verify row vs `cycle × Δtok/cycle` (`max E(k)/cost(k+1)` — weak-skew MoE widens cold misses per extra row!); align draft vocab to target language; disable under multi-user batching if net-negative | Non-mutating deferred GDN/KDA/conv rollback (keep per-row verify states to avoid re-running kept rows) + exact RoPE positions; test `2-turn` replay with snapshot boundary |
| **Multi-GPU / I/O & Iterative Denoisers** | Pinned DMA for all formats (never pageable staging); defrag VRAM + `empty_cache` before graph capture; warm `mmap` weights with background `8 MiB` `pread` + recycle streaming layer buffers; verify P2P with real `cudaMemcpyPeer` + `__threadfence_system()` | Over PCIe 3.0 without NVLink: layer-pipeline micro-batching beats TP collectives `2–2.5×` on prefill; use `O_DIRECT` only for huge sparse n-gram tables, buffered page cache for streaming experts | Keep occasional side towers on lent-VRAM block streaming (`0 GiB` permanent VRAM); for iterative causal denoisers/world models, cache step-1 post-RoPE K/V & run steps `2..S` at `T=1` (`~87%` work cut) + precompute deterministic `AdaLN`/`AdaRMS` tables once |

### 3a. Attention Verification Checklist (Hybrid / Long-Context / Speculative Verify)

Before editing or certifying any attention decode/verify/MTP kernel, verify all 5 invariants:

| # | Invariant | Required Pattern | Anti-Pattern to Eliminate |
|---|---|---|---|
| 1 | **1-READ KV** | Keep all GQA Q-heads sharing one KV head inside a **single CTA** (1 KV DRAM read shared across all Q-heads/rows; `multiquery-imma-single-kv-read`). | Never spawn `grid.x = GQA_groups` when `L_ctx > L2` (`KV_GQA_MULTI_READ`: multiplies KV DRAM reads by `GQA_groups`). |
| 2 | **Makespan `n_splits` from runtime `*d_pos_ptr`** | Size `n_splits` via integer makespan from runtime `*d_pos_ptr` (or 2 context-length decode graph buckets). | Never size `n_splits` from `N_TOK` (breaks short-prompt + long-decode) or static `kv_cap` (over-splits short contexts). |
| 3 | **Warp-parallel Stage-2 merge** | Launch Stage-2 merge with `grid >= sm_count` (`waves >= 1.0`) over SoA `part_ml[split][head]` (1 warp per `(head, d_slice)`). | Serial `grid < sm_count` reduce (`STAGE2_SPLITKV_MERGE_UNDERFILLED`) or AoS partial buffers causing uncoalesced reads/writes. |
| 4 | **Runtime early-exit BMMA-KV** | Check `eff_pos <= topk + 576 -> sel_cnt = -1` inside device kernel so short contexts take exact dense path with zero coarse scan overhead. | Host `if (N_TOK > topk + 576)` guard (silently skips BMMA-KV on short-prompt + 27K decode!). |
| 5 | **Zero legacy non-Split-KV attention** | Maintain **one** unified Split-KV attention template covering `M=1` / `MTP` / `B2B` / `Verify`. | Parallel kernel zoo (`k_mtp_attn_decode_k5v5` alongside `k_attn_decode_k5v5_dp4a_m1` or duplicate `splitkv_reduce`). |

---

## 4. Automated Recipe Lookup & Advisory

Query curated `WIN`/`CONDITIONAL`/`ANTI` recipes directly by operator, bottleneck, or profile manifest:
```bash
DIAG="<path-to-gpu-profile-triage>/scripts/gpu_diag.py"
python3 "$DIAG" advise /tmp/diag_manifest.json --backend cuda
python3 "$DIAG" recipes --backend cuda --op attention --verdict WIN,ANTI
```
See full index in [references/recipes-index.md](recipes-index.md).
