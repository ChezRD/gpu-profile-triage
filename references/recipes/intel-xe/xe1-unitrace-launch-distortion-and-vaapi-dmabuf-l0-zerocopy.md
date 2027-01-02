---
id: xe1-unitrace-launch-distortion-and-vaapi-dmabuf-l0-zerocopy
op: e2e.verification
technique: xe1-unitrace-profiling-overhead-calibration-and-vaapi-dmabuf-l0-zerocopy
bottleneck: measurement
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, unitrace / PTI, VA-API iHD 26.4.3, Level Zero NEO 26.44, xe KMD 7.0)
regime: calibrating `unitrace` timing distortion on short decode kernels and zero-copy `VA-API (VDBOX/VEBOX) -> DMA-BUF -> L0` VLM frame ingestion on DG2
verdict: CONDITIONAL
effect: On Arc A750 (`2400 MHz`), `unitrace` injects **`+4.40 to +5.91 us/launch`** of per-kernel instrumentation tax — inflating `3.24 us` short decode launches **`2.36-2.68x`** (`7.64-8.68 us`) and `60.0 us` medium kernels **`+6.9-12.5%`** (`64.15-67.51 us`), so wall-time decode A/B must run unprofiled; meanwhile, zero-copy **`VA-API (iHD 26.4.3)` -> `vaExportSurfaceHandle(DRM_PRIME_2)` (`15.1 us`) -> L0 `zeMemAllocDevice(DMA_BUF)` (`16.6 us`)** imports a `1080p` NV12 surface (`3.13 MiB`) directly into Level Zero in **`31.7 us`** (`rc=0x0`, `mod=0x100000000000009` Tile4).
model-scope: any Intel Xe profiling workflow using `unitrace` (`xe-trace`) or VLM/multimodal runtime ingesting decoded video/image frames from VDBOX/VEBOX into Level Zero
preconditions: engineer benchmarks short decode kernels under `unitrace` or imports hardware-decoded frames from `libva` into Level Zero compute kernels
failure-modes: comparing decode tok/s or micro-kernel A/B latency under `unitrace --device-timing` / `--chrome-device-logging` (inflates `<= 5 us` kernels `2.36-2.68x` and masks real wins); reading an imported VA-API DMA-BUF surface linearly without accounting for `I915_FORMAT_MOD_4_TILED` (`0x100000000000009`) layout
---

## Hardware & Mathematical Mechanism

Direct silicon calibration on `Intel Arc A750 (acm-g10, locked 2400 MHz, unitrace PTI, libva 1.24 / iHD 26.4.3, Level Zero NEO 26.44, 0 dmesg errors)`:

### 1. `unitrace` Per-Launch Measurement Distortion (`500x` Tiny `3.24 us` vs `100x` Medium `60.0 us` Kernels)

| Profiling Mode (`acm-g10 @ 2400 MHz`) | Tiny Kernel (`3.24 us` base) | Tiny Inflation | Medium Kernel (`60.00 us` base) | Medium Inflation |
|---|---:|---:|---:|---:|
| **Unprofiled baseline** | **`3.24 us/launch`** | `1.00x` | **`60.00 us/launch`** | `1.00x` |
| `unitrace --chrome-device-logging` | `7.64 us/launch` | **`2.36x` (`+4.40 us`)** | `67.51 us/launch` | `+12.5%` (`+7.51 us`) |
| `unitrace --device-timing` | `8.57 us/launch` | **`2.65x` (`+5.33 us`)** | `65.91 us/launch` | `+9.9%` (`+5.91 us`) |
| `unitrace --chrome-call-logging --chrome-device-logging` | `8.68 us/launch` | **`2.68x` (`+5.44 us`)** | `64.15 us/launch` | `+6.9%` (`+4.15 us`) |

### 2. Zero-Copy `VA-API (VDBOX/VEBOX) -> DMA-BUF -> Level Zero` VLM Bridge (`1920x1080` NV12, `3.13 MiB`)

- `vaCreateSurfaces(VA_RT_FORMAT_YUV420, 1920, 1080)` + `vaExportSurfaceHandle(VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2)`: **`15.1 us`** (`objs=1`, `size=3,133,440 B`, `drm_format_modifier = 0x100000000000009` = `I915_FORMAT_MOD_4_TILED`).
- `zeMemAllocDevice` with `ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF`: **`16.6 us`** (`rc=0x0`), zero-copy L0 read `rc=0x0`.
- **Total handoff overhead:** **`31.7 us`** (`0` CPU copies, `0` PCIe round-trips; usable via `libva.so.2` + `libva-drm.so.2` even without `libva-dev` headers).

1. **Why `unitrace` Inflates Short Decode Kernels `2.36–2.68x`:** `unitrace` wraps every `zeCommandListAppendLaunchKernel` with timestamp event hooks and host record logging (`~4.4–5.9 us/launch` fixed tax), mirroring CUDA's `--cuda-graph-trace=node` trap (`+27.5%` / `9.7x`). On `40`-layer decode streams with `~150–300` short kernels/token, `unitrace` can add `~0.8–1.6 ms/token` of fake wall time.
2. **Tile4 Layout Requirement on VA-API DMA-BUF Import:** `iHD 26.4.3` exports default NV12 surfaces in `I915_FORMAT_MOD_4_TILED` (`0x100000000000009`). VLM vision kernels must either import the DMA-BUF as an OpenCL/L0 tiled image (via TMU hardware detiling) or request a linear `VEBOX` `VAEntrypointVideoProc` conversion output before linear buffer reads.

## Actionable Rule

1. **Use `unitrace` Strictly for Per-Kernel Attribution, Never for Decode Wall-Time A/B Comparisons:** For `<= 15 us` kernels, `unitrace` adds `+4.4–5.9 us/launch` (`2.36–2.68x` distortion); always run final wall-time A/B and `ablate` unprofiled (or via `pmu`/host steady_clock).
2. **Import VDBOX/VEBOX VLM Frames Into Level Zero via `DRM_PRIME_2` DMA-BUF (`31.7 us` Total):** Avoid copying decoded `1080p`/`4K` frames through host RAM; handle `Tile4` (`0x100000000000009`) via TMU image import or `VEBOX` linear output.

## Verification & Falsifier

- Compare unprofiled `steady_clock` wall-time against `unitrace --chrome-device-logging` wall-time before reporting decode tok/s; if kernel mean duration `< 15 us` and wall-time delta `> 15%`, discard `unitrace` wall-time and report unprofiled timings.
- Verify `desc.objects[0].drm_format_modifier` on `vaExportSurfaceHandle`: `0x0` = linear, `0x100000000000009` = `Tile4`.
- **Falsifier:** For heavy prefill kernels (`>= 500 us/launch`), `unitrace`'s `~5 us/launch` tax drops below `1%`, making `unitrace` wall-time accurate within noise.

## Pitfalls

- Running `unitrace` without `/opt/intel/oneapi/compiler/latest/lib` in `LD_LIBRARY_PATH` can fail to load `libsvml.so` on systems with oneAPI-built `unitrace`.
- Interpreting `unitrace` wall-time regressions on `M=1` decode as real GPU slowdowns when they are pure `+5 us/launch` instrumentation inflation.

## Related Recipes

- [xe1-l0-event-pool-churn-kernel-timestamp-and-counter-based-events](xe1-l0-event-pool-churn-kernel-timestamp-and-counter-based-events.md)
- [xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3](xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3.md)
- [nsys-cuda-graph-trace-node-distortion](../pipeline-autonomy/nsys-cuda-graph-trace-node-distortion.md)
