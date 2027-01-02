---
id: xe1-non-xe-offload-tmu-media-rtu-bcs0-ccs-l3
op: e2e.pipeline
technique: dg2-fixed-function-offload-inventory-and-bcs0-ccs-l3-driver-traps
bottleneck: engine-contention
hardware: Intel Arc / Xe1 (acm-g10 / DG2; probe Xe2 bmg-g21/g31 queue counts & `lsc_load_2d`)
regime: exploiting DG2 non-Xe fixed-function hardware (TMU, `cl_intel_media_block_io`, RTU, VA-API VDBOX/VEBOX) and avoiding single-`BCS0` / no-op L0 extension traps on `i915` and `xe` KMD 7.0
verdict: CONDITIONAL
effect: DG2 exposes real non-Xe offloads — 28x TMU bilinear LUT (`498.6 Gsamples/s`, `1.41x` faster, 8-bit fractional precision), `cl_intel_media_block_io` (`1,342.5 GB/s`), 28x RTUs, and VA-API VDBOX/VEBOX (`cl_intel_va_api_media_sharing`) — while single `BCS0` serializes `H2D+D2H` (`1.00x`) and chokes active `CCS0` compute `2.05-7.03x` on `xe` KMD 7.0 (`CCS0_D2H+BCS0_H2D` hits `14.30 GB/s` only when compute is idle), L0 CCS compression (`1.000x`) and L3 reservation (`nullptr`) are no-ops, and Mesa ANV exposes only `1` Vulkan queue.
model-scope: any VLM, spatial-lookup, or multi-engine compute/transfer runtime on Intel Arc DG2
preconditions: runtime considers offloading LUTs, 2D block loads, video preprocessing, async DMA, hardware compression, or L3 pinning to DG2 fixed-function engines
failure-modes: 8-bit TMU fractional quantization error (`~2e-3`) on softmax/RoPE, `2.05-7.03x` `CCS0` slowdown from concurrent `BCS0` H2D on `xe` KMD, `1.00x` serialization on `BCS0 H2D+D2H`, and silent `1.000x` no-op on `ZE_MEMORY_COMPRESSION_HINTS`
---

## Hardware & Mathematical Mechanism

Live silicon inventory and benchmarks on Intel Arc A750 (`acm-g10` / DG2, Linux `i915` and `xe` KMD `7.0`, L0/OCL `26.44`, Mesa ANV `25.2.8`, VA-API `iHD 26.4.3`):

| Fixed-Function Unit / API | Verdict | Verified DG2 Measurement | Operational Boundary |
|---|---|---|---|
| 28x TMU Samplers (`read_imagef` LUT) | CONDITIONAL | `498.64` vs `352.54 Gsamples/s` XVE ALU (`1.41x`) | Exact `8.0`-bit fractional grid (`texel_frac_err = 0.001953` = `1/256`); forbidden for FP32 softmax/exp/RoPE |
| Sampler/DataPort 2D Block (`cl_intel_media_block_io`) | WIN | `1,342.5 GB/s` (`intel_sub_group_media_block_read_ui8`) | Hardware 2D OOB clipping on DG2 (Alchemist lacks Xe-HPC/Xe2 `lsc_load_2d`) |
| 28x RTU (`ZE_extension_raytracing`, `VK_KHR_ray_query`) | CONDITIONAL | `maxRayRecursionDepth=31` | Spatial BVH / sparse range queries only; ANTI for dense tensors (BVH build cost) |
| 2x VDBOX + VEBOX/SFC (`VA-API 1.24` + OCL sharing) | WIN | Zero Xe-core footprint (`VAEntrypointVideoProc`, `Stats`, codecs) | Ideal for VLM frame decode/resize/CSC/denoise |
| Single Copy Engine `BCS0` (`ord=1`, `numQueues=1`) | ANTI (w/ compute) | Solo H2D `11.27`, D2H `10.82`, D2D `210.7 GB/s`; `H2D+D2H` = `1.00x` | On `xe` KMD 7.0, chokes active `CCS0` `2.05-7.03x` (`prio=LOW` ignored); `CCS0_D2H+BCS0_H2D` = `14.30 GB/s` (`+33.5%`, `86.2%` DDR4-3000) only when `CCS0` compute is idle |
| L0 Compression (`ZE_extension_memory_compression_hints`) | ANTI (`i915`) | All-zero `206.17` vs uncomp `206.28` vs random `206.00 GB/s` (`1.000x`) | Returns `ZE_RESULT_SUCCESS (0x0)` as a silent no-op |
| L0 L3 Reservation (`ZE_extension_cache_reservation`) | ANTI | `Cache[0]=16 MiB`, `flags=0x0`, `zeDeviceReserveCacheExt == nullptr` | Unsupported on DG2 |
| Mesa ANV Vulkan Queues | CONDITIONAL | `1` queue family (`queueCount=1`) | Blocks multi-queue async compute/transfer overlap in Vulkan |

1. **Non-Xe Offloads With Real Headroom:** TMU bilinear interpolation offloads clamping and interpolation off XVE/SFU at `1.41x` whenever `1/256` fractional coordinate error is acceptable; `cl_intel_media_block_io` supplies native `1.34 TB/s` 2D block reads on `image2d_t` where Alchemist lacks `cl_intel_subgroup_2d_block_io`; VA-API + `cl_intel_va_api_media_sharing` keeps VLM preprocessing completely off Xe-cores.
2. **Single-`BCS0` & `xe` KMD Contention:** Because DG2 has a single blitter (`BCS0`), concurrent `BCS0` H2D + D2H serializes `1.00x` (`24.35` vs `24.36 ms`). Splitting `CCS0_D2H (28 WGs) + BCS0_H2D` reaches true PCIe full-duplex `14.30 GB/s` on `xe` KMD `7.0` (`0.98x` on `i915`), but `BCS0` H2D alongside active `CCS0` compute slows quantized MoE XMX/dequant `4.76-7.03x`, `bw_stream` `2.20x`, and `xmx_heavy` `2.05x`.

## Actionable Rule

1. Offload coarse LUTs to TMU samplers strictly where `1/256` fractional error is tolerated; use `cl_intel_media_block_io` for hardware 2D block loads on DG2 and `VA-API + cl_intel_va_api_media_sharing` for VLM frame preprocessing.
2. Never schedule concurrent `BCS0` H2D alongside active `CCS0` compute on `xe` KMD + `26.44`; restrict `CCS0_D2H + BCS0_H2D` (`14.30 GB/s`) to dedicated swap bursts when `CCS0` compute is idle, and use `by_cpu=1` (`<= 48 KiB`) or `fused_eu_h2d` during active compute.
3. Prefer Level Zero (`ZE_experimental_mutable_command_list`, `ZEX_counter_based_event`) over Mesa ANV when multi-engine scheduling or low-latency graph updates are required.

## Verification & Falsifier

- Verify `ZE_MEMORY_COMPRESSION_HINTS` with an all-zero vs random `128 MiB` D2D copy (`ratio > 1.15x` required to prove active compression).
- Verify `BCS0 || CCS0` on any new KMD/L0 release by timing a real compute kernel solo vs concurrent `BCS0` H2D (`slowdown <= 1.05x` required before enabling overlap).
- **Falsifier:** Battlemage (`bmg-g21`/`g31`) or future `xe` KMD releases may add dual copy engines, active CCS compression, or `lsc_load_2d`; probe queue counts and bandwidth live.

## Pitfalls

- Trusting `ZE_RESULT_SUCCESS` from `ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_COMPRESSED` without measuring zero-buffer D2D bandwidth masks a silent `1.000x` no-op.
- Using TMU `read_imagef` interpolation for softmax/RoPE silently introduces `~2e-3` quantization error from its 8-bit fractional coordinate grid.
- Scheduling `BCS0` H2D + `BCS0` D2H concurrently expecting full-duplex PCIe serializes at `1.00x` on single-`BCS0` DG2 hardware.

## Related Recipes

- [xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d](xe1-xe-kmd-bcs0-choke-by-cpu-48k-cliff-and-fused-eu-h2d.md)
- [xe1-resident-mailbox-volatile-fence-ccs0-bcs0-and-hangcheck](xe1-resident-mailbox-volatile-fence-ccs0-bcs0-and-hangcheck.md)
- [xe1-slpc-600mhz-pl1-2000mhz-and-dg2-pcie-bridge-quirks](xe1-slpc-600mhz-pl1-2000mhz-and-dg2-pcie-bridge-quirks.md)
- [bmma-bitplane-pq-crossover-and-dual-ce-dma-overlap](../pipeline-autonomy/bmma-bitplane-pq-crossover-and-dual-ce-dma-overlap.md)
