# `ballot-32x8-bbox-fp16-count-overflow-and-cublas-warmup`

- **Op:** `e2e.pipeline`
- **Bottleneck:** `host-sync`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Four `sm_89 @ 2535 MHz`-verified runtime/postprocess fixes: `(32, 8)` warp-ballot + CTA SMEM bbox extraction speeds 4K mask cropping **`3.30–3.32×`** (`eq=1`), `FP16` `288×288` binary-count `sum` overflows to `inf` (and naive `2^-8` loses **`-1,920`** past `2048`!), serializing `cuMemHostAlloc` first-touch before `cublasCreate` cuts `touch` **`5×`** (`99 -> 19 ms`) and `cublasCreate` **`40×`** (`100 -> 2.4 ms`), and `CUDA_MODULE_LOADING=EAGER` still hits `56–71 ms` cold `cuBLAS` without a tiny `64×8×64` warmup (**`0.082 / 0.106 ms`** after warmup).

## Mechanism & Math
1. **`(32, 8)` horizontal warp-ballot + CTA SMEM bounding-box extraction:**
   - A `(16, 16)` block splits every warp across two 16 B rows and pounds 4 global `bounds[]` addresses with per-thread atomics. Launching `dim3(32, 8)` aligns 1 warp to 1 exact `32 B` `uint8_t` sector; `__ballot_sync(0xFFFFFFFFu, on)` + `__ffs`/`__clz` reduces each tile to 4 SMEM `atomicMin/Max` ops, emitting only 1 global atomic set per CTA. Global-only ballot without CTA SMEM staging barely helps at `25–95%` density due to 4-address atomic contention.
2. **`FP16` binary-count overflow (`82,944 > 65,504`) and dyadic precision trap:**
   - Aggressive strongly-typed FP16 graph conversion rewrites `.float()` casts back to FP16, so `sum(-1).sum(-1)` on `288×288` binary masks overflows to `+inf` (`inf/inf = NaN`). Averaging row-first (`mean(-1) * 288`) cancels `1/W` and stays within `±16` (`err=0` at `82,944`). Beware scaling by `2^-8` (`dyadic * 256`): once the running FP16 sum crosses `2048`, `ULP` jumps above integer step and loses **`-1,920`** at `82,944`.
3. **`cublasCreate` vs `cuMemHostAlloc(64 MiB)` first-touch stall:**
   - Running `cublasCreate` concurrently on a background thread while the main thread allocates and touches fresh pinned `cuMemHostAlloc` pages causes both threads to stall together (`~95–105 ms` in `10/10` cold runs). Pre-touching pinned slots first drops `touch` `5×` and `cublasCreate` `40×` (leaving only one-time `cuInit` / context init).
4. **`CUDA_MODULE_LOADING=EAGER` does not eliminate `cuBLAS` first-call init:**
   - Under `CUDA 13.5` on `sm_89`, `EAGER` moves `~750–890 ms` into `cublasCreate` (vs `2–6 ms` lazy) yet the first `cublasGemmEx` / `cublasSgemm` call still stalls **`56.1 / 71.2 ms`**. A one-shot dummy `64×8×64` warmup drops the first real call to **`0.082 / 0.106 ms`** under `EAGER` (under lazy default, a new problem shape still pays `8.9 / 14.0 ms`).

## Actionable Rule
1. Use `dim3(32, 8)` + `__ballot_sync` + `__ffs`/`__clz` + CTA SMEM reduction for 2D mask bounding-box extraction.
2. Never sum `> 65,504` binary mask elements in FP16; use INT32/FP32 counts, or for ratio-only FP16 graphs use `mean(-1).sum(-1)` (not naive `2^-8` prescaling above `2048`).
3. Pre-allocate and touch pinned host buffer pages (`1 B / 4 KiB`) **before** invoking `cublasCreate` in another thread.
4. Always pair `cuBLAS` initialization with a tiny `64×8×64` dummy call of each precision path (`GemmEx` / `Sgemm`) if first-request latency matters; do not rely on `CUDA_MODULE_LOADING=EAGER` alone.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `CUDA 13.5`):**
  - `bbox 4K` (`eq=1`): `1%`: `16×16_at = 0.214`, `32×8_at = 0.203`, `32×8_bal = 0.203`, **`32×8_bal_smem = 0.171 ms` (`1.25×`)**; `25%`: `0.571 -> 0.545 -> 0.546 ->` **`0.172 ms` (`3.32×`)**; `95%`: `0.570 -> 0.546 -> 0.547 ->` **`0.173 ms` (`3.30×`)**.
  - `FP16` `288×288`: `on=50000`: `naive=49984, mean*288=50004 (+4), dyadic*256=49984 (-16)`; `on=65504`: `naive=65504, mean*288=65520 (+16), dyadic*256=65504 (0)`; `on=70000`: **`naive=inf`**, `mean*288=69984 (-16)`, `dyadic*256=69504 (-496)`; `on=82944`: **`naive=inf`**, **`mean*288=82944 (0)`**, **`dyadic*256=81024 (-1920)`**.
  - `cublasCreate` + `cuMemHostAlloc(64 MiB)` (`10 × 2` cold runs): concurrent `touch = 94.3–104.4 ms`, `cublas = 95.1–105.5 ms` vs serialized **`touch = 17.9–21.4 ms` (`5×`), `cublas = 2.2–3.0 ms` (`40×`)**, total `95–106` vs `94–102 ms`.
  - `cuBLAS` cold-start (`mode 0..3`):
    - No warmup: `GemmEx` default `first = 88.736 ms`, `EAGER` `create = 892.07 ms, first = 56.084 ms`; `Sgemm` default `first = 62.720 ms`, `EAGER` `create = 795.35 ms, first = 71.177 ms`.
    - With `64×8×64` warmup: `GemmEx` default `warm = 72.40, first = 8.915 ms`, **`EAGER` `first = 0.082 ms` (`second = 0.022 ms`)**; `Sgemm` default `warm = 49.58, first = 13.962 ms`, **`EAGER` `first = 0.106 ms` (`second = 0.024 ms`)**.
- **Falsifier:** In `dim3(32, 8)` ballot bbox, guarding `if (y >= H) return;` is safe only because `threadIdx.y` is warp-uniform when `blockDim.x == 32`.

## Pitfalls
- Skipping CTA SMEM reduction in ballot bbox leaves `25%`/`95%` density stuck at `0.546 ms` instead of `0.172 ms`.
- Assuming `CUDA_MODULE_LOADING=EAGER` removes first-token `cuBLAS` jitter actually *adds* `~750–890 ms` to startup while leaving the `56–71 ms` first-call stall intact.
