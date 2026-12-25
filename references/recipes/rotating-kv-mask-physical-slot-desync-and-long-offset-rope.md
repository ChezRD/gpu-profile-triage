# `rotating-kv-mask-physical-slot-desync-and-long-offset-rope`

- **Op:** `kv-cache`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda,metal`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Building sliding-window masks before a multi-token rotating KV cache append desyncs physical columns (4/90 failures, 0.03125 error on left-padded batches), sparse `n_kv_max` under-reporting silently drops valid keys, and zero-offset RoPE gates (`5.49e-5`) hide `60x-7400x` FP32 phase drift at `8K-131K` offsets.

## Mechanism & Math
1. **Rotating-Cache Mask vs Physical Slot Desync:** When a circular/rotating KV cache performs a multi-token update (especially with unequal left-padded requests in a batch), physical slot indices wrap around capacity. Constructing the attention visibility mask *before* the multi-token slot update—or using a stale logical index—misaligns mask columns with physical KV slots (`8` wrong mask bits, `0.03125` attention output error on the shorter left-padded sequence even while all stored K/V values and offset counters are exact!).
2. **Sparse Mask Hint (`n_kv_max`) Truncation:** Sparse tiled attention kernels that rely on a per-row `n_kv_max` upper bound on finite mask entries silently truncate valid keys—even when large-negative finite mask entries (not `-inf`) occupy the count—with zero fallback.
3. **Long-Offset RoPE Phase Loss:** Computing $\theta = \text{pos} \cdot \omega_i$ in `float32` at large context positions (`8,192` to `131,072`) loses trigonometric argument-reduction precision (`~0 -> 0.0021 -> 0.0339` max error), while merging Q+K into a single RoPE call with scalar offsets on step-2 strided views breaks batch/offset broadcasting.

## Actionable Rule
1. Generate or bind sliding-window/rotating-cache attention masks **strictly from the post-update physical slot-to-logical-position map**, and test unequal left-padded batches across wrap-around boundaries with `Q=0` (exact mean-of-V oracle).
2. Count *all* finite mask entries (including large negative finite values) in sparse `n_kv_max` bounds, or fail closed if exceeded.
3. Always gate RoPE kernels at maximum target offset (`>= 8192..131072`) with non-contiguous/step-2 strided views—never `offset=0` alone—and compute phase/trigonometry in higher precision or range-reduced form when `pos >= 8192`.

## Verification & Falsifier
- **Empirical probe:** FP32 RoPE `pos * inv_freq` error vs FP64 grew from `0.000000` (`pos=0`) to `0.000916` (`pos=8192`, `916×`) and `0.007419` (`pos=131072`, `7419×`; up to `0.033861` in tested long-prompt F32 trajectories).
- **Falsifier:** Run the `Q=0` rotating-cache wrap-around test across unequal batch lengths (`4/90` catches slot desync immediately) and assert RoPE `max_abs_err` at `pos = max_seq_len` against an FP64 complex-rotation oracle.

## Pitfalls
- Validating KV cache rotation only on single-token appends (`T=1`) or equal-length batches, and validating RoPE only at `pos=0..512`.
