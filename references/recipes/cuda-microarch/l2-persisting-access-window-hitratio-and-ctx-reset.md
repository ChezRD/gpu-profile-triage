# `l2-persisting-access-window-hitratio-and-ctx-reset`

- **Op:** `cuda.kernel`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Pinning a hot working set larger than `persistingL2CacheMaxSize` (`22 MiB` on `sm_89`) with `hitRatio=1.0` thrashes L2 (`-23.2%` slowdown at `36 MiB`), whereas scaling `hitRatio = 0.85 * set_aside / hot_bytes` flips to `1.19x` (`1.46x` over `hitRatio=1.0`).

## Mechanism & Math
On `sm_80+`, `cudaLimitPersistingL2CacheSize` reserves up to `prop.persistingL2CacheMaxSize` (`22 MiB` of `32 MiB` L2 on `sm_89`) for `cudaAccessPropertyPersisting` lines. Setting `cudaStreamAttributeAccessPolicyWindow` with `hitProp = cudaAccessPropertyPersisting` and `missProp = cudaAccessPropertyStreaming` protects reused buffers (e.g., hot KV/state) from eviction by large streaming scans. However:
- If `num_bytes > set_aside` and `hitRatio = 1.0`, every access tries to pin inside `set_aside`, causing continuous mutual eviction (thrashing) in the reserved L2 partition.
- Setting `hitRatio = min(1.0, (0.85 * set_aside) / hot_bytes)` probabilistically pins a fitting subset (`<= set_aside`) while treating the remainder as `Streaming`, eliminating thrashing.
- Persisting line tags outlive the stream attribute until explicitly cleared with `cudaCtxResetPersistingL2Cache()`.

## Actionable Rule
1. Query `prop.persistingL2CacheMaxSize` and `prop.accessPolicyMaxWindowSize`; set `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside)`.
2. Clamp `win_bytes = min(hot_bytes, prop.accessPolicyMaxWindowSize)` and set:
 `hitRatio = min(1.0f, 0.85f * float(set_aside) / float(hot_bytes))`.
3. Immediately after the persisting phase ends (and after setting `num_bytes = 0`), call `cudaCtxResetPersistingL2Cache()` so subsequent normal kernels regain full L2 capacity.
4. Under MIG, L2 set-aside is disabled; under MPS, configure via `CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT` at daemon startup.

## Verification & Falsifier
- **Empirical probe:**
 - `hot = 24 MiB`: `base = 0.828 ms` -> `hitRatio=1.0: 0.710 ms (1.17x)`.
 - `hot = 36 MiB`: `base = 1.906 ms` -> **`hitRatio=1.0: 2.349 ms (0.81x, thrashing!)`** vs **`hitRatio=0.52: 1.607 ms (1.19x, 1.46x vs hitRatio=1.0)`**.
- **Falsifier:** If a kernel has no concurrent/interleaved streaming traffic evicting the hot buffer (e.g., pure sequential GEMV reading weights once), L2 persistence adds zero gain (`1.00x`).

## Pitfalls
- Two concurrent streams both requesting `hitRatio = 1.0` over `set_aside` bytes will thrash each other; split `hitRatio` proportionally (`<= 0.5` each) or reserve `set_aside` for the dominant consumer only.
