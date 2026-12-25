# GPU Profile Triage — Signal → Root Cause → Fix Matrix

Synthesizes NVIDIA Nsight Systems (`nsys` 2026.3), Nsight Compute (`ncu` 2026.3), MIT Han Lab's six-dimension diagnosis playbook, and bare-metal pure-INT CUDA invariants.

## 1. System-Level (`nsys`) Patterns

| Pattern / Finding | Signal in `gpu_diag.py nsys` | Root Cause | Fix |
|---|---|---|---|
| **CPU-Bound Gaps / Launch Bubble** | `gpu_idle_pct > 2%`, `idle_gap_chains` before kernels via `cudaGraphLaunch` / `cudaMemcpy` / `cudaStreamSynchronize` | Host-driven loop, blocking D2H readback, or CPU tree/scheduling logic between launches | Move control flow into GPU `CUDA Graph WHILE` / device-side update kernels (`0 H2D`, `0..1 D2H` at end); if a safety drain (`.item()`/sync) cannot be removed, **pre-stage host work BEFORE the drain** (post-drain ops pay `2–4×` + `~16 µs` re-entry; launch position beats launch count) |
| **Dependent Dispatch Scaling** | Long chain of small/medium kernels inside graph or eager stream | Dependent launch boundary grows with producer grid size (`~0.7 µs` at `<=256` CTAs -> `~2.4 µs` at `4K` -> `~7.6 µs` at `13K` CTAs) | Price every fusion by the **producer's grid size** and only count removals on the **critical path** (parallel/non-critical removals save `~0`) |
| **PCIe / Pageable / VRAM Frag** | `h2d_calls > 0`, `d2h_calls > 1`, `pageable_memcpy_calls > 0`, or `20×` sudden prefill craters near VRAM cap | Unpinned staging (`~2.7 GB/s`), interleaved prep temporaries causing PCIe host-spill, or un-warmed `mmap` first-touch faults | Pin DMA (`cudaMallocHost`); stage/defrag & `empty_cache` before graph capture; warm `mmap` prepared weights with background `8 MiB` `pread` (never per-page touch walk) |
| **SM Starvation (Small Grid)** | `SM_STARVED(grid < sm_count)` or `waves_per_sm < 1.0` | Parallelizing only over small batch `B` or small `N` leaves SMs idle | Batch independent rows to fill grid, concatenate sibling weights along `N` (widening `N` keeps K-reduction bit-exact and raises bytes/launch), or add Split-K / Split-KV strictly when `grid < sm_count` |
| **Partial Last Wave / Tile Quantization** | `PARTIAL_WAVE`, `max/avg > 2×`, or **flat kernel latency while seq/work grows `8×–64×`** | Tail CTAs, or oversized kernel tile (`BM128` for `expected_m=8..32`) + 255-reg occupancy cap wasting `>10×` math | Size splits to multiples of `sm_count`; pick `BM32`/`BM64` by expected `M` (never `BM16` that re-reads weights); sweep seq length (`8->64`) before blaming DRAM BW |
| **FP Materialization in INT Pipe** | `MUTABLE_HALF_OUT_PTR` or `AUDIT_FP_BUFFERS` (`half*`/`float*` intermediates) | Writing GEMM outputs to `half*` / `float*` before epilogue/norm/argmax | Fuse epilogue (`SiLU*up -> int8`, `resadd`, `argmax`/`topk`, `qkv -> int8`) directly from `int32` accumulators; for fused value epilogues replace `x/(1+exp(-x))` (`~60` SASS ops) with `tanh.approx` identity (`~3` ops) |
| **Redundant DRAM Re-Reads** | Kernel far below attainable single-launch floor or repeating KV/expert/weight reads per query | SIMT per-query attention, per-row MoE expert re-reads, or 2-copy state commit | Multi-query TC `IMMA` / shared-CTA split-K decode (1 warp per row, 1 KV read); tile-major MoE dispatch (dedups repeated experts bit-exactly); 1-copy `Ozaki-2`/`INT32` state; **certified quantized screen** (`Q8` bound -> exact recheck of `~1` survivor) for exact `lm_head` argmax |
| **Host Polling & Grid-Barrier Overhead** | `AUDIT_HOST_POLLING_LOOP` (`usleep`/`sleep_for` on mapped memory) or `BARRIER_BOUND` on megakernel `gsync` | `usleep(50)` / `sleep_for` adds `50–15,600 µs` jitter and masks P8 idle ramps even when `nsys` active window shows `0.6%` idle; software grid barriers (`red.release.gpu` + `ld.acquire.gpu`) emit `MEMBAR.ALL.GPU` + `CCTL.IVALL` (`~0.55 µs` + L1 wipe/barrier) | Eliminate host sleep-polling via GPU `CUDA Graph WHILE` or blocking `cudaEventSynchronize`; default to CUDA Graph Conditional `WHILE`/`SWITCH` unless split-barrier work-stealing beats `N_barriers * 0.55 µs + L1 reload` |
| **MoE Routing Atomics & PCIe Offload** | `ATOMS` (`atomicAdd`/`atomicMin`) stalls in `group_coalesce`/`lru_plan`, or `NSYS_PCIE_MEMCPY` on offloaded experts/lookup tables | Per-lane atomics serialize under Zipfian routing; `B=1` H2D copy-on-miss loses below break-even reuse $n^* \approx 6\text{--}10$ tokens on PCIe4 x8; shallow lookup layers (`W_1 ~ 0.3 ms`) expose NVMe latency | Aggregate warp atomics via `__match_any_sync` + `__popc` + leader `atomicAdd` (`7.5×` on skewed `E=16`); run `B=1` cold experts on overlapped CPU / reserve KV headroom before pinning; allocate `>= 50%` lookup row cache to earliest short-window layer |
| **Silent Dispatch / Shape Fallback** | Fast path enabled in config/flags but wall time unchanged | Real routed shapes (`M=1/2`, non-contiguous view, missing mask predicate) silently miss fast path and hit fallback | Verify **per-shape hit counts** in trace/profiler; never assume a config flag or kernel whitelist executed on the hot path |

## 2. Attainable Roofline, 4-Bucket Headroom & Six-Dimension (`ncu`) Triage

### 2a. Honest Attainable Roofline & 4-Bucket Conservation (Before Judging Saturation)
Never judge saturation from a vendor datasheet peak or naive `bytes / peak_bw`:
- **Single-launch bytes set the real BW ceiling:** Below `~32 MiB/launch`, memory throughput follows `t ≈ t_0 + bytes / BW_attainable` (a `2 MiB` launch can attain only `~20–25%` of datasheet BW even for pure `memcpy`). Measure dual anchors on the exact machine after a compute keep-warm pass (short memory probes after host sync suffer GPU P-state clock droop): **read-only reduction (RO)** for weight-streaming GEMV, **read+write copy (RW)** for elementwise/KV/norm (`10–20%` lower), and **dispatch floor (`t_0`)**.
- **Conserved 4-bucket ledger:** `physical_floor_ms + kernel_excess_ms + idle_overhead_ms + unattributed_ms == untraced_reference_ms`.
  - `|unattributed| > 25%` (or `> 10%` near saturation) -> **`DIAGNOSE`** (fix trace blind spots / subtract observer overhead before tuning).
  - **`GPU-busy = 99%` is NOT saturation:** If `GPU-busy = 99%` while `DRAM < 35%` (memory-bound) or `TC < 40%` (compute-bound), you have massive `kernel_excess_ms`.
  - **Constraint Tax (`PIVOT`):** Once `attainable_pct >= 80%` with clean autonomy/spills, stop micro-tuning kernels and quantify work-reduction headroom locked behind precision, determinism, or algorithm contracts (`speculation`, `quantization`, `coarse KV pre-filter`, `head screening`).
- **Ceilings expire after every merged win:** Re-price previously skipped directions whenever baseline wall time drops — a `2 ms` op that was `1%` before can become `>8%` after the main bottleneck is fixed.

### 2b. Kernel-Level (`ncu`) Six-Dimension Triage

Always read all six dimensions together before proposing a fix:

1. **Occupancy & Launch (`waves_per_sm`, `grid`, `regs`, `shared_mem`):**
   - `waves < 1`: SM starved (Pattern A).
   - `theo_occ >= 50%` but `achieved_occ << theo_occ`: stall-bound or tail imbalance (not launch geometry).
   - **Register-cap & CTA-downshape anti-traps:** Cap registers **only** when natural `REG` exceeds the cap, registers are the active occupancy limiter, SASS actually changes, and spills stay `0` (or net faster). Never blindly downshape CTAs for small `M` (e.g. `M128/4-warp -> M64/2-warp` removes latency hiding and can regress `~15%`).
2. **Thread-Block Balance & Tile Quantization:** Check per-SM active cycle min/max spread and PM timeline shape (gradual falling edge = tail effect; sawtooth = missing double-buffering). If `dram_pct < 10%` on attention/GEMM, sweep sequence/M (`8 -> 64`): flat latency proves **tile quantization + reg-limited occupancy**, not recoverable DRAM bandwidth.
3. **Warp Stalls (`pcsamp` / `per_warp_active.pct` / `per_issue_active.ratio`):**
   - `long_scoreboard > 30–40%` + `dram_pct < 30%`: **memory-latency-bound** -> unroll loads, multi-stage `cp.async`, fix coalescing, raise occupancy.
   - `long_scoreboard > 30%` + `dram_pct >= 75%`: **DRAM-BW-bound** -> reduce bytes moved (lower bitwidth, fusion, L2 reuse, sparsity/speculation).
   - `mio_throttle > 8%`: **LSU/SMEM/MUFU queue saturated** -> split `cp.async` bursts across sub-tiles, hoist preload, prefer `LDSM.x4`, reduce `LDS`/bank conflicts.
   - `short_scoreboard > 25%` / `wait`: **dependency chain / SMEM / SFU latency** -> keep recurrent state in registers, interleave independent accumulators, use `__fdividef` / `tanh.approx` (`~3` ops vs `~60` ops for IEEE `SiLU`).
   - `barrier > 15%`: **sync overhead** -> replace CTA barriers with `__shfl_*_sync` (butterfly XOR reduce across multiple keys simultaneously), double-buffer SMEM to cut barriers in half, fix warp divergence.
   - `not_selected` / `selected`: **healthy** (plenty of eligible warps / productive issue).
4. **Tensor Cores (`sm__pipe_tensor_cycles_active`):**
   - `0%` on matrix/attention/recurrence ops with high `fma_pct` -> move onto `IMMA`/`BMMA` (`p*q < 8` only)/`WGMMA`/`tcgen05`.
   - Consumer Ada (`sm_89`) physical `IMMA` ceilings: `kScaleK=0` `>= 80%`, `kScaleK=128` `>= 60%`, `kScaleK=32` `>= 40–45%`, `Ozaki-2` `>= 75%`.
   - Always verify the exact MMA fragment-to-output lane writeback map before perf tuning (a single omitted lane/column term keeps output finite while collapsing cosine to `~0.1`).
5. **Memory & Caches (`dram_pct`, `l1_hit`, `l2_hit`, `sectors/req`, `local_ld/st`, `shared_bc`):**
   - `local_ld + local_st > 0` or `STACK > 0 B`: **register spill** -> remove runtime-indexed local arrays, align `__launch_bounds__` / `RegCapPolicy`, inspect `nvdisasm --print-life-ranges`.
   - `shared_ld_bc > 10k` or `UncoalescedSharedAccess` (`STS.128`/`LDSM.16.M88.4`): **bank conflicts** -> match XOR shift to `uint4` row width (`(row>>2)&1` at 32 B, `(row>>1)&3` at 64 B, `row&7` at 128 B); on `float[R][128+pad]`, **never** pad by `+8` (`2-way`) or `+16` (`4-way`) floats—use `+4` floats (`+16 B`) or `col4 ^ (row & 7)`; replace predicated `if (valid) cp.async else st.shared` with 4-arg `cp.async(..., valid ? 16 : 0)`; prove statically with `z3-layout` + `faial-bc` / `faial-cost --metric bc`.
   - `mio_throttle > 8%` / `short_scoreboard`: note `__shfl` shares the `0.5 inst/clk` SM-wide LSU pipe with `LDS`, and scalar `F2I`/`I2F`/`F2F` shares the 2-credit `VQ_MUFU` queue with `MUFU` (even predicated-off `@!P` reserves credits); use `0x4B400000` IMMA magic-bias (`0 I2F`), `half2` `F2FP`, 3-`PRMT` register codebooks (`<=16` entries), and `*3 + PRMT + dp4a.u32.s32` for 5-trit unpack instead of SMEM LUTs.
   - `64K` Prefill & Low-Bit Attention: on consumer `sm_89` (`34` SMs @ `2535 MHz`), `HMMA.F32 = 44.1T`, `HMMA.F16 / QMMA.F32 = 88.3T`, `IMMA.S8 / QMMA.F16 = 176.5T`, SFU `MUFU.EX2 = 1.38 T-ops/s` (`ex2.approx.f16x2` still lowers to `2× MUFU.EX2.F16`). Use lazy binade softmax rebase (`RMARGIN`/`RTHRESH`), GQA-heads-in-`M=16`, `PSHIFT=8..11` for low-bit `P` (never fixed `round(p*127)` which zeroes `95–100%` of 4K–64K mass!), and subtract per-channel $\mu_K$ BEFORE Hadamard rotation on Keys.
   - `sectors/req > 1.25x` ideal (`4` for 4B, `8` for 8B, `16` for 16B) -> flip thread-to-data layout (SoA / SMEM transpose / `LDG.128` or explicit aligned `LDG.256` union loads so `ptxas` does not scalarize); verify statically with `faial-cost --metric ua` (or `ua-sat`).
   - `bytes/sector_st < 16` -> pack sparse writes via warp shuffle or SMEM before coalesced store; verify with `faial-cost --metric ua --only-writes`.
   - Warp divergence / low active lanes -> check `faial-cost --metric active` and `faial-cost --metric count` before running hardware `ncu`.
   - `fp64_pipe > 0%` -> stray `double` literal; add `f` suffix.
   - **`IMAD.WIDE` / `IMAD.HI` (`4.0 cyc/warp`) vs `FFMA` (`1.0 cyc/warp`) & `BAR.SYNC` vs `MUFU` (`gpu_diag.py audit --binary` -> `sass_pipe_audit`):** Pure-INT is mandatory for global/SMEM buffers and `IMMA`/`dp4a`/`BMMA` matrix loops, but for 1D in-register scalar arithmetic never blindly replace `FFMA` (`1.0 cyc/warp`) with `int64` Q31 (`IMAD.WIDE`, `4.0 cyc/warp`, `+142%` regression) or `__mulhi` (`IMAD.HI`, `4.0 cyc/warp`, `+6.7%` regression), and never add an extra `BAR.SYNC` to hoist `<= 4` `MUFU` ops (`+11%` regression). Require weighted cycle delta $\Delta C = 1.0\Delta\text{FFMA} + 2.0\Delta\text{INT32/IMAD} + 4.0\Delta\text{IMAD.WIDE/HI} + 2.0\Delta\text{I2F/F2I} + 8.0\Delta\text{MUFU} < 0$; replace constant `/3` (`IMAD.HI`) with `(x * 171) >> 9`.
   - `> 100%` reported DRAM BW is **L2/SLC reuse** (or under-counted traffic), not hardware oversubscription — annotate explicitly, never cap.
6. **NCU Built-In Expert Rules (`--apply-rules yes`):**
   - Read `Estimated Speedup%` first, then cross-check against raw counters (NCU estimates can overstate small-grid, bank-conflict, or L2-compression impact).

## 3. Bare-Metal Inference Rules & Measurement Traps (Playbook SSoT)

Distilled from `docs/research/inference-optimization-playbook/` (138 silicon experiments across 7 model families):

### Bare-Metal GPU & Memory Rules
1. **Separate macro-block (weight reuse) from activation tile:** Load weights once to serve a macro-block (`4K–57K` tokens) while keeping attention/GDN/KDA tiled (`512–2048`) to prevent `O(T^2)` score blowup and repeated weight fetches. Stop growing chunk size once temp scratch evicts resident weights/experts needed by the next phase.
2. **8-warp latency hiding & full-block cooperative unpack:** A single warp per 16 rows stalls waiting on global loads (`100 vs 118 tok/s` slower than scalar); use `8` warps striding rows with next-block prefetch (`~745 GB/s`). For sub-4-bit prefill on `sm_80+`, widen `kTK` (`32 -> 64`) so all 256 threads cooperatively dequantize into SMEM via `uint4` (`2.4–3.3×` speedup).
3. **Kernel parameter footprint & reduction parity:** Adding even 1 extra field to a pass-by-value kernel struct can cost `2–3%` of prefill; keep kernel params compact. Keep fixed reduction order (`__fadd_rn`) for `M=1 == verify_window` bit-exactness, and never mismatch fusion across stage boundaries (e.g. fused `add2+rmsnorm` inside vs unfused at boundary causes 1-ULP divergence). Guard Ampere MMA with `__CUDA_ARCH__ >= 800` so `sm_75` does not break silently.
4. **Device-side sampling & exact recurrent rollback:** Never D2H full `157K–248K` vocab logits (`~0.8 ms/tok`); do on-device `argmax`/confidence cutoff or 1024-bin histogram top-k on GPU. For speculative decode on hybrid GDN/KDA/SSM, write speculative state to `state_tmp` leaving committed `state` untouched, and replay `0..a-1` in registers on partial accept.
5. **Linear cost-model split (`gpu_diag.py cost-fit`):** Fit `t = a + b*x` (`x = rows`, `misses`, or `kv_len`). If `b*x` is `< 20%` of total time, stop tuning placement/KV/window and attack the constant term `a` (kernels, graphs, fusion); if `b*x` dominates, attack bytes/misses/rows first.
6. **Sparse-attention hybrid KV math:** Before quantizing KV on hybrid SSM/GDN/MLA models with few attention layers, compute actual VRAM freed — saving `< 150 MiB` gives `0%` speed gain while flipping greedy hashes.
7. **Eliminate silent fallbacks & staging copies:** `Pageable` H2D/D2H falls back to `~2.7 GB/s` CPU staging. `cudaMalloc` failures, mismatched model names, or broken IOMMU P2P (`cudaDeviceCanAccessPeer` without a real `cudaMemcpyPeer` + `__threadfence_system()` write probe) silently disable fast paths (EP, drafters, CUDA Graphs, snapshots) — always assert fast-path activation in logs and `nsys`.
8. **Exact page-mass oracle before sparse attention:** Run an exact mass oracle on a real tile before writing sparse attention kernels — single-mean page approximations underestimate dropped softmax mass `~4.5×`, and ideal page selection often still requires `>65%` payload once selector metadata is priced.
9. **Speculative verify identity & marginal depth pricing:** Give every speculative verify row the exact `M=1` kernel reduction order/identity (`verify == L×M=1` bit-exact); non-exact changes on greedy speculative suites re-draw text and can cut accepted tokens/cycle `4–10%` despite faster prefill. Price draft depth by `Δcycle` per extra verify row vs `cycle × relative Δtok/cycle`, never fixed depth rules. Keep per-row GDN/SSM state from verify forward so partial-accept rollback doesn't burn `~38%` of round time re-running kept rows.
10. **Reshape the problem before replacing tuned vendor GEMMs:** When `N` sibling projections share one input, concatenate weights along `N` (widening `N` keeps K-reduction bit-exact and raises bytes/launch) rather than batching across the batch axis (non-exact) or hand-writing a slower kernel.

### Measurement & Quality Gate Traps
- **Quiet box first (`gpu_diag.py env-check`):** Abandoned `nvtop` polling collapses decode (`11–20 tok/s`); desktop/other GPU apps shrink cache budgets and shift output (`KL ~ 0.023`). Always prewarm every arm (avoid cold first-touch cuBLAS/cuDNN ramp illusions) and compare strictly inside one ABAB / control-candidate-control run at pinned clocks (`P2` vs `P0` shifts absolute numbers `~10%`).
- **Measure CUDA-event GPU time under graph capture, not eager wall time:** Eager-only `1.5×` backend wins often reflect launch overhead that vanishes to `1.00×` inside a captured CUDA Graph; likewise, isolated single-weight microbenchmarks sit L2-hot (`1.03×`) and hide true HBM-reload speedups (`1.68×` on distinct-weight sweeps).
- **`nsys` and `ncu` hide CUDA Graph kernels** unless captured with `--cuda-graph-trace=node` (`nsys`) and `--graph-profiling node` (`ncu`).
- **Short tests, forced answers & short rollouts lie:** Short synthetic tests promised `+27%` where real generation gave `+2%`; forced-answer replay inflates draft acceptance (`0.89–0.90` vs `0.83–0.86`). On autoregressive rollouts that feed back their own output, rounding drift compounds — a gate shorter than production length can score `0.000` error at 36 steps and explode (`43%` bytes differing) at 200 steps. Always gate at **full production length**, bound the **worst single step**, and report **mean**, **worst full answer (min)**, and **worst rolling window** — reject any change that lifts min while dropping mean.
- **Non-monotonic compositions & silent layout traps:** Mixed-precision / quantized layer masks are non-monotonic — always re-gate the full composed configuration. Deleting `.contiguous()` before `zeros_like`/`empty_like` can silently preserve strided non-contiguous layouts inside CUDA Graphs while passing `T=1` probes — always probe the widest shape.
- **3-level quality gate, 2-turn boundary & multi-context matrix:** (1) Arithmetic-preserving kernel rewrite -> bit-exact logits/IDs at `T=0` including window edge & rejected last draft; (2) Numeric change (quant/chunk/tile) -> median KL + changed top-1 count against stock noise floor + read actual multi-language text (mean KL misses garbage!); (3) **Always run a 2-turn replay with cache/snapshot in between** (a 1-token boundary shift passes Turn 1 `100%` and breaks on Turn 2) and gate defaults across **short + mid + long contexts** (`gpu_diag.py diff --matrix 4K=... 16K=... 64K=...`).
- **Plateau stop rule:** After **3** consecutive changes inside noise (`±0.5%` session / `±1.5%` read / `±5%` decode), STOP guessing, re-profile, and recompute the attainable cost-model ceiling (and consult `gpu_diag.py advise`).

## 4. Useful Built-In NVIDIA CLI Commands (2026.3)

```bash
# Pinned-clock nsys capture with graph node tracing and C locale
sudo -n nvidia-smi -lgc <MHZ>,<MHZ>
LC_ALL=C nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node \
  --force-overwrite=true -o <out_base> <cmd>
sudo -n nvidia-smi -rgc

# Built-in NVIDIA nsys expert recipes (run directly on .nsys-rep or .sqlite)
nsys recipe gpu_gaps --input <trace.nsys-rep>
nsys analyze -r gpu_gaps,gpu_time_util,cuda_api_sync,cuda_memcpy_sync --format json <trace.sqlite>

# Pinned-clock ncu capture with full metrics + source + built-in rules (graph-aware)
LC_ALL=C sudo -n ncu --set full --import-source yes --apply-rules yes \
  --graph-profiling node --clock-control none -k "regex:<KERNEL>" -c 1 -o <out.ncu-rep> <cmd>

# Static formal verification & memory-cost bounds via bundled warm Docker (<2s, no GPU required):
python3 "$DIAG" docker ensure faial
python3 "$DIAG" faial <file.cu> --mode all -b <N> -I "$SRC" [--instantiate 'ns::k_foo<...>(...)'] [--strict-cost]
python3 "$DIAG" docker down   # optional immediate cleanup of warm TTL containers
```
