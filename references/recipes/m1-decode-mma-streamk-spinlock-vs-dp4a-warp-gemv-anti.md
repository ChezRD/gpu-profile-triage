# `m1-decode-mma-streamk-spinlock-vs-dp4a-warp-gemv-anti`

- **Op:** `gemm.decode`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Running `block_m=16` MMA kernels with Stream-K global spin-locks (`locks` + `atomicAdd`) on `M=1` single-batch decode achieves only `32%-65%` of peak DRAM bandwidth (`321-655 GB/s` on a `1008 GB/s` GPU) due to 15/16 wasted MMA rows, `BAR.SYNC` staging, and atomic reduction overhead; use `0 BAR.SYNC`, `ATOM==0`/`RED==0` `dp4a` warp-GEMV with `LDG.E.EF` (`85%-90%` peak) for `M=1..4`.

## Mechanism & Math
At `M = 1` (single-user decode), linear projections are purely memory-bandwidth-bound with arithmetic intensity $\text{AI} \le 2\text{ FLOP/B}$. Routing `M = 1` through a batched Tensor Core GEMM (`block_m = 16`, multi-stage SMEM `cp.async` + `BAR.SYNC`, Stream-K spin-lock epilogue) introduces three structural penalties:
1. **15/16 Wasted MMA Tile Rows:** Every `m16n8k32` instruction pads `M=1` into 16 rows, burning register file space and SMEM/barriers for zero extra useful weight reuse.
2. **Stream-K Global Spin-Lock & Atomic Reduction Contention:** Spin-waiting on a global `int32_t* locks` array + `atomicAdd` epilogue stalls SMs at the end of a short (`~6–20 us`) decode projection and breaks deterministic floating-point/integer reduction order (`ATOM > 0`).
3. **Empirical Bandwidth Gap:** Measured on `8192 × 8192` quantized GEMM at `M = 1` on a `1008 GB/s` consumer GPU (`sm_89`), `block_m=16` Stream-K MMA reaches only **`321–655 GB/s` (`32%–65%` peak DRAM)**, whereas a `0 BAR.SYNC` warp-cooperative `dp4a` GEMV with `LDG.E.EF` reaches **`85%–90%` peak DRAM**.

## Actionable Rule
1. Split decode dispatch cleanly by batch size:
   - **`M = 1..4`:** Run a dedicated `0 BAR.SYNC`, `ATOM == 0 / RED == 0` warp-GEMV (`dp4a` + `LDG.E.EF`, verified with `gpu_diag.py sass-verify --expect atom_red_zero ldg_streaming`).
   - **`M >= 8..16` (speculative verify / batched decode / prefill):** Switch to Tensor Core `IMMA`/`OMMA` GEMM (`LDSM` / `cp.async`), keeping deterministic 2-stage Split-K strictly when `grid < sm_count` and `K > 5120`.
2. Never use global spin-lock Stream-K epilogues when bit-exact determinism or `M=1` low-latency decode is required.

## Pitfalls & Falsifiers
- **Crossover point shifts with quantization width & `N`:** For ultra-wide `N` (`lm_head`) or `M >= 8` speculative trees, `IMMA` overtakes `dp4a` GEMV because register-direct `dp4a` loses weight reuse across rows — verify the exact `M` crossover on target hardware via `gpu_diag.py diff`.
