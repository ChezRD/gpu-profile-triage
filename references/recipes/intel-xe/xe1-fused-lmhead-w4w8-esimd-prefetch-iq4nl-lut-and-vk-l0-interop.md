---
id: xe1-fused-lmhead-w4w8-esimd-prefetch-iq4nl-lut-and-vk-l0-interop
op: gemm.projection
technique: xe1-fused-lmhead-two-stage-esimd-prefetch-l3uc-cliff-iq4nl-lut-and-vk-l0-dmabuf
bottleneck: memory-bandwidth
hardware: Intel Arc Alchemist DG2 / Xe1 (acm-g10, 28 Xe-cores, 448 XMX, OpenCL 3.0 / Level Zero NEO 26.44, SYCL ESIMD, Mesa ANV 25.2.8)
regime: large-vocab `LM Head` (`V=245K`), ESIMD `xmx::dpas` + `lsc_prefetch`/`L1S_L3UC` `M`-crossover, GGUF `IQ4_NL`/`Q4_K` online XMX dequant, and `Vulkan ANV <-> Level Zero` DMA-BUF interop
verdict: WIN
effect: Four calibrated DG2 levers (`2400 MHz`, `0` spills, `0 B` priv, exact parity, `0` dmesg errors): (1) on `V=245,760, D=2048` `LM Head` (`M=8`), fusing register/SLM `argmax` cuts `3.192 -> 1.763 ms` (**`1.81x`**, `0` D2H logits), and **two-stage `W4 (240 MiB) -> exact W8 top-256`** hits **`1.209 ms` (`2.64x` vs D2H, `1.46x` vs fused W8)**; (2) **ESIMD `xmx::dpas`** beats OpenCL `dpasw` `+9-33%` (`M=16: 0.088 ms`, `M=64: 0.131 ms`), with **`L1S_L3UC` `0%` tax at `M=16` yet `2.13-2.81x` ANTI at `M=64..256`** and `lsc_prefetch(L1UC_L3C)` `-10.1%` at `M=16` vs `+6.9%` at `M=64`; (3) GGUF **`Q4_K` SWAR** (`0.075 ms`) beats `IQ4_NL` **`2.21x`**, and for `IQ4_NL` **`32-bit SLM LUT` (`0.149 ms`) beats `__constant` (`0.167 ms`) and `shfl` (`0.459 ms`, `r[a0.*]=64`, `3.08x` ANTI)**; (4) **`Vulkan ANV <-> L0` DMA-BUF** shares `4 MiB` ReBAR VRAM bidirectionally zero-copy in `626.9 us`.
model-scope: any large-vocab LLM, GGUF quantized runtime, ESIMD XMX GEMM, or hybrid Vulkan/L0 engine on Intel Arc DG2
preconditions: runtime evaluates `V >= 150K` `LM Head`, uses SYCL ESIMD `lsc_prefetch` / `L1S_L3UC` on XMX GEMM, unpacks `IQ4_NL`/`Q4_K` into `dpasw.s8`, or shares VRAM between Mesa ANV and Level Zero
failure-modes: copying `[M, 245K]` FP32 logits D2H (`7.5 MiB` at `M=8`) wastes `1.81-2.64x` on `LM Head`; enabling `L1S_L3UC` streaming on `M >= 64` prefill weights destroys L3 reuse (`2.13-2.81x` slowdown); issuing `lsc_prefetch` on DRAM-bound `M=16` GEMM adds `-10.1%` LSC queue tax; unpacking `IQ4_NL` via `sub_group_shuffle` emits `r[a0.*]=64` (`3.08x` slower than 32-bit SLM LUT)
---

## Hardware & Mathematical Mechanism

Direct silicon measurements on `Intel Arc A750 (acm-g10, locked 2400 MHz, Level Zero NEO / IGC 26.44, oneAPI ESIMD, Mesa ANV 25.2.8, 0 dmesg errors)`:

### 1. Large-Vocab `LM Head` (`V = 245,760, D = 2048, W8 = 480 MiB / W4 = 240 MiB`, Exact Token Parity)

| `LM Head` Mode (`M=1` & `M=8`) | Latency (`us/tok`) | D2H Bytes | Speedup |
|---|---:|---:|---:|
| `M=1` Unfused `W8` + `1 MiB` D2H + CPU argmax (**ANTI**) | `1.869 ms` (`1,869 us`) | `983 KiB` | `1.00x` |
| `M=1` Fused `W8` + Register/SLM Argmax (`0` logits buf) | `1.677 ms` (`1,677 us`) | `0 B` | `1.11x` |
| `M=8` Unfused `W8 dpasw` + `7.5 MiB` D2H + CPU (**ANTI**) | `3.192 ms` (`399.0 us`) | `7.5 MiB` | `1.00x` |
| **`M=8` Fused `W8 dpasw` + Reg/SLM Argmax (`0` D2H)** | **`1.763 ms` (`220.4 us`)** | **`0 B`** | **`1.81x` WIN** |
| **`M=8` Two-Stage `W4 (240M)` `dpas.s4` -> Exact `W8` Top-256** | **`1.209 ms` (`151.1 us`)** | **`0 B`** | **`2.64x` vs D2H (`1.46x` vs W8)** |

### 2. ESIMD `xmx::dpas` + `lsc_prefetch` + `L1S_L3UC` Weight-Reuse Crossover (`N=K=4096, W8=16 MiB`, `0` SWSB Stalls)

| Batch `M` | ESIMD `L1C_L3C` (no pref) | `+ lsc_prefetch L1UC_L3C` | `L1S_L3UC` Streaming | OpenCL `dpasw` Ref | Takeaway |
|---:|---:|---:|---:|---:|---|
| **`16`** (`1` M-tile) | `0.089 ms` (`6.05 T`) | `0.098 ms` (`-10.1%` **ANTI**) | **`0.088 ms` (`190.8 GB/s`, WIN)** | `0.096 ms` (`+9%` ESIMD) | **Use `L1S_L3UC`, skip prefetch!** |
| **`64`** (`4` M-tiles) | `0.140 ms` (`15.34 T`) | **`0.131 ms` (`+6.9%`, `16.39 T`, WIN)** | `0.298 ms` (**`2.13x` ANTI!**) | `0.174 ms` (`+33%` ESIMD) | **Use `L1C_L3C` + `lsc_prefetch`!** |
| **`256`** (`16` M-tiles) | `0.378 ms` (`22.74 T`) | **`0.366 ms` (`+3.3%`, `23.45 T`, WIN)** | `1.064 ms` (**`2.81x` ANTI!**) | — | **Never `L1S_L3UC` on reused weights!** |

### 3. GGUF `IQ4_NL` (16-Entry LUT) & `Q4_K` Online Dequant -> `dpasw.s8` (`M=8, N=K=4096, 8 MiB W4`)

| Unpack Path into `dpasw.s8` (`0` spills, `0 B` priv) | Latency (`W4 BW`) | `xe-audit` ISA Note | Speedup vs `const` |
|---|---:|---|---:|
| **`k_q4k_swar_dpasw`** (linear `(x & 0x0F0F0F0F) - 0x08080808`) | **`0.075 ms` (`111.1 GB/s`)** | `0` `IND_GRF`, `0` `UGM_D8` | **`2.21x` (Linear WIN)** |
| **`k_iq4nl_slm_lut_dpasw`** (`__local int lut[16]`) | **`0.149 ms` (`56.4 GB/s`)** | `EXACT`, `3.08x` vs `shfl` | **`1.12x` (Best `IQ4_NL`)** |
| `k_iq4nl_const_lut_dpasw` (`__constant char[16]`) | `0.167 ms` (`50.3 GB/s`) | `EXACT`, `32x` `UGM_D8_D16` | `1.00x` |
| `k_iq4nl_regtree_dpasw` (15-select mux tree) | `0.279 ms` (`30.1 GB/s`) | `480` ALU ops/`K=32` | `0.60x` |
| `k_iq4nl_shfl_lut_dpasw` (`sub_group_shuffle`) | **`0.459 ms` (`18.3 GB/s`)** | **`r[a0.*]=64` (`IND_GRF`)** | **`0.36x` (ANTI)** |

### 4. Bidirectional `Vulkan ANV <-> Level Zero` DMA-BUF Zero-Copy Bridge (`4 MiB` ReBAR VRAM)

- `vkGetMemoryFdKHR(VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)` = **`16.1 us`** (`rc=0`) + L0 `zeMemAllocDevice(ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF)` = **`610.8 us`** (`rc=0x0`) = **`626.9 us`** one-time setup. Verified **`PASS_1M_WORDS`** (`VK -> L0`) and **`0xbeef7777` (`BIDIR_EXACT`, `L0 -> VK`)** — enabling hybrid engines that run Mesa ANV (`slm atomic_fadd`) and Level Zero/ESIMD (`L1S_L3UC`, `i4`/`i2` XMX) over the exact same physical VRAM allocation.

## Actionable Rule

1. Never copy `[M, V]` logits D2H (`AUDIT_XE_LMHEAD_LOGITS_D2H`); fuse register/SLM `argmax`/`top-K` into `LM Head`, and use two-stage `W4 -> exact W8 top-256` screening on `V >= 150K` for `2.64x` speedup at `M=8`.
2. In ESIMD `xmx::dpas`, restrict `L1S_L3UC` streaming strictly to `M <= 16` (`1` M-tile, `AUDIT_XE_ESIMD_L3UC_REUSE_CLIFF`), and enable `lsc_prefetch(L1UC_L3C, 2-ahead)` only at `M >= 64`.
3. For GGUF 4-bit weights on Xe1 XMX, prefer linear SWAR (`Q4_K`, `2.21x`); when `IQ4_NL` non-linear LUT is required, stage it in a `32-bit` `__local int lut[16]` (`3.08x` over `sub_group_shuffle`).

## Verification & Falsifier

- Run `gpu_diag.py xe-audit --src-dir <src> --dump-dir <bin>`: catches `AUDIT_XE_LMHEAD_LOGITS_D2H`, `AUDIT_XE_ESIMD_L3UC_REUSE_CLIFF`, and `IND_GRF` (`r[a0.*]`).
- **Falsifier:** If non-greedy sampling requires exact full-vocabulary temperature/top-p over all `245K` tokens without top-256 truncation, use fused `W8` register/SLM top-K (`1.763 ms`, `0` D2H) instead of two-stage `W4 -> W8`.

## Pitfalls

- Leaving `cache_hint::uncached` (L3UC) enabled in a shared ESIMD GEMM template used for both decode (`M <= 16`) and prefill (`M >= 64`) silently regresses prefill `2.13-2.81x`.
- Implementing `IQ4_NL` LUT via `sub_group_shuffle` (which works well on CUDA `__shfl_sync` / RDNA) triggers `64x r[a0.*]` indirect GRF indexing on IGC `26.44` (`3.08x` slower).

## Related Recipes

- [xe1-dflash-dspine-single-cycle-xmx-swapab-slm-verify-and-moe-union](xe1-dflash-dspine-single-cycle-xmx-swapab-slm-verify-and-moe-union.md)
- [xe1-lsc-l3uc-bypass-5x-kv-protection-and-replay-vs-megakernel](xe1-lsc-l3uc-bypass-5x-kv-protection-and-replay-vs-megakernel.md)
- [xe1-mesa-anv-brw-vs-igc2644-and-xe2-bmg-trap-matrix](xe1-mesa-anv-brw-vs-igc2644-and-xe2-bmg-trap-matrix.md)
