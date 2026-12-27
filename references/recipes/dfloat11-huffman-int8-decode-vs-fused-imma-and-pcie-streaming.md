# `dfloat11-huffman-int8-decode-vs-fused-imma-and-pcie-streaming`

- **Op:** `gemv.quant`
- **Bottleneck:** `memory-bandwidth`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Unfused Huffman/DFloat11 weight decompression (`read -> materialize DRAM -> read`) amplifies DRAM traffic to `22.5 bpw` and runs `2.91x` slower than direct INT8 GEMV on cold DRAM (`1,528.6 us` vs `525.0 us`), whereas a fused on-the-fly 2-level SMEM LUT decode (`6.5 bpw -> __dp4a`) hides behind cold DRAM latency for `1.28x` speedup (`410.6 us`, `326.9 GB/s` effective BW) — reversing to `2.53x` slower when weights fit in L2.

## Mechanism & Math
Entropy-coded weight formats such as DFloat11 (`arXiv:2504.11651`: exploiting ~2.6-bit BF16 exponent entropy via Huffman coding to ~11 bpw with hierarchical SRAM LUTs and Blelloch prefix sums) or Huffman-compressed INT8 (`~6.5 bpw`) reduce storage and bus transfer volume, but their net runtime depends strictly on whether decompression is fused and where the bottleneck sits:
1. **Unfused materialization trap (`read comp + write W + read W`):** Decoding compressed weights (`b_comp` bits/weight) into an intermediate `int8_t`/`bf16` DRAM buffer (`b_uncomp` bits/weight) and launching a second GEMV/GEMM kernel costs $b_{\text{comp}} + 2 b_{\text{uncomp}}$ bits/weight of DRAM traffic (`6.5 + 16 = 22.5 bpw` for INT8, `11 + 32 = 43 bpw` for BF16). On cold DRAM, the `2.8x` traffic amplification guarantees a severe slowdown unless the unpacked matrix is reused across a large batch `M >> 1` (prefill) or streamed over a slower PCIe/NVMe link (`13–24 GB/s` vs `255+ GB/s` DRAM).
2. **Fused on-the-fly SMEM LUT decode (`b_comp` bits/weight, 0 DRAM write):** Keeping a compact 2-level LUT (`<= 1.5 KiB` SMEM, preloaded once per CTA) and feeding decoded `int8x4` directly into `__dp4a` / `IMMA` cuts cold-DRAM bytes by $b_{\text{uncomp}} / b_{\text{comp}}$. When the workload exceeds L2 (`>= 4x L2`), DRAM dominates (`~91%` DRAM util) and the LUT/SMEM decode (`~60%` SM util) overlaps with memory latency. When weights reside in L2 (`< 32 MiB`), SM/SMEM LUT latency becomes exposed and direct fixed-width INT8/INT4 wins by `2x+`.

## Actionable Rule
1. **Never** run unfused Huffman/DFloat11 decompression to DRAM on `M = 1` or small-batch decode when weights already fit in VRAM; it costs `2.8–2.9x` extra DRAM traffic.
2. Use **fused** on-the-fly 2-level SMEM LUT decompression (`0` intermediate DRAM buffer) only when: (a) compressed weights strictly exceed L2 (`cold DRAM`) or cross a slow host/PCIe/NVMe bus (`13–24 GB/s`), and (b) decode ALU + SMEM LUT cycles remain below DRAM fetch time (`DRAM% >= 85%`, `SM% < DRAM%`).
3. For L2-resident layers or compute-bound batched GEMM (`M >= 16`), prefer fixed-width SWAR/register-direct formats (`INT8`/`INT4`/`2-bit` with `IMMA`) over variable-length Huffman decoding.

## Verification & Falsifier
- **Independent `sm_89 @ 2535 MHz` silicon proof** (`32768 x 4096` = `128.0 MiB` INT8 vs `104.0 MiB` 6.5b Huffman, `4x` L2, `0 B` stack, `faial DRF 12/12 PASS`, `4/4 compute-sanitizer PASS`, `ncu` pinned `2535 MHz`):
  - **Direct INT8 (`8.0 bpw`):** `525.03 us` (`255.6 GB/s` DRAM, NCU `DRAM=93.6%`, `SM=10.1%`, `regs=37`, `occ=85.1/100%`, `BC=0/0`).
  - **Unfused Huffman (`22.5 bpw` DRAM roundtrip):** `1,528.63 us` (**`2.91x` slower**; unpack kernel alone `DRAM=91.0%`, `SM=57.8%`).
  - **Fused 2-level SMEM LUT (`6.5 bpw -> __dp4a`):** `410.58 us` (**`0.78x` = `1.28x` faster**, `265.6 GB/s` real compressed DRAM BW, **`326.9 GB/s` effective weight BW**; NCU `DRAM=91.4%`, `SM=59.5%`, `regs=32`, `occ=88.9/100%`).
  - **L2-warm reversal (`4096 x 4096` = `16 MiB` < `32 MiB` L2):** Direct INT8 `14.30 us` (`1,172.8 GB/s` L2) vs Fused LUT `36.18 us` (**`2.53x` slower**) vs Unfused `125.96 us` (`8.81x` slower).
- **Falsifier:** For prefill (`M >= 64`) where an unpacked weight tile is reused `>= 8x` in `IMMA` or when weights stream over PCIe/NVMe (`<= 24 GB/s`), unfused block-level decompression amortizes the write-back cost and can beat uncompressed transfer; verify with end-to-end wall time including DMA.

## Pitfalls
- Benchmarking Huffman/DFloat11 kernels on small `4096 x 4096` (`16 MiB`) tensors inside a `32 MiB+` L2 cache hides the cold-DRAM win and flips the ranking by `> 3x`.
- Placing a 2-level Huffman LUT in `__constant__` memory instead of `__shared__` causes up to `32x` serialization per divergent lookup.
