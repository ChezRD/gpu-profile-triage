# `tensor-core-h16-fwht-and-64k-register-split`

- **Op:** `rmsnorm`
- **Bottleneck:** `mio-throttle`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Performing $H_{16}$ Hadamard butterflies via `mma.m16n8k16` with register-computed sign patterns replaces `SHFL` LSU traffic on 256-to-64K FWHT, factoring two full 128-pt Sylvester transforms per warp (`H_128 = H_16 ⊗ H_8`) into `4× HMMA` (`0 SHFL`, `0 B` SMEM, `0` barriers, **`2.25×` faster** than 20-`SHFL` FWHT on `sm_89`: `11.4` vs `25.7 us`), while register-halving upper 128 columns keeps 64K FP16 inside 64 KiB SMEM.

## Mechanism & Math
Warp-shuffle FWHT saturates the SM-wide `0.5 warp-inst/clk` LSU pipe (`mio_throttle`) at large hidden sizes ($N \ge 4096$). Instead, a 256-point transform factors as $H_{16} \otimes H_{16}$:
1. Each lane synthesizes its exact $H_{16}$ A-fragment in registers (`sign = __popc(row & k) & 1`) with zero global/SMEM reads.
2. Two back-to-back `mma.sync.aligned.m16n8k16` calls transform a `uint4` (8-element FP16/BF16) packet into the $H_{16} \otimes H_{16}$ domain with **zero `__shfl` instructions**, moving butterfly arithmetic off LSU onto the Tensor Core pipe.
3. Transposing across 256-element packets via `packet_of(row, col) = row * (Cols/8) + (col ^ (row & 7))` + `ldmatrix.m8n8.x2.trans` eliminates SMEM bank conflicts. At $N = 65536$ (128 KiB FP16, exceeding `sm_89`'s 100 KiB SMEM limit), holding the upper 128 columns of each packet row in registers (`uint2 saved[]`) while sweeping the lower 128 columns through SMEM halves SMEM to **64 KiB**, preserving a single DRAM read+write.
4. **Zero-shuffle 2-row `H_128 = H_16 ⊗ H_8` in `4× HMMA` (`0` `SHFL`, `0 B` SMEM, `0` barriers):** Treating two 128-elem rows as `16 × 8` tiles per warp, Stage 1 applies $H_{16}/4$ (`0x3400` prevents FP16 repack overflow) across 2 `mma.m16n8k16` calls; Stage 2 packs `(u0,u1)+(w0,w1)` and `(u2,u3)+(w2,w3)` directly into B-fragments (exploiting C->B lane match!) and applies block-diagonal $I_2 \otimes H_8$ across 2 `mma.m16n8k16` calls, rescaling by `4/sqrt(128) = 1/sqrt(8)` (overlaps `cp.async` weight staging inside GEMM K-loops). **Critical sign mask:** zero off-diagonal 8×8 blocks (`(m ^ k) & 8`) AND mask popcount to `((m & 7) & (k & 7))` so bit 3 (`8 & 8`) does not negate the lower $H_8$ block!
5. For quantization rotation, partitioning global $H_N$ into $B=128$ subspaces ($I_{N/B} \otimes H_{128}$) cuts transform ops by $1 - \log_2 B / \log_2 N$ (`49.5%` at $N=4096$) and allows activation-side inverse rotation while weights stay 100% pure-INT.

## Actionable Rule
1. For $N \ge 4096$ Hadamard/FWHT on `sm_80+`, replace `__shfl_xor_sync` butterflies with register-$H_{16}$ `mma.m16n8k16` packets + XOR-swizzled `ldmatrix.trans` SMEM transpose.
2. At $N = 65536$ on `sm_89` (`100 KiB` SMEM limit), stage upper-half columns in `uint2` registers (`64 KiB` SMEM) instead of splitting into 2 DRAM passes.
3. Apply subspace $H_{128}$ on activations before quantization so weights remain pure-INT inside K-loops.

## Verification & Falsifier
- **Source & Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `nvcc 13.5`):**
  - `H_128` (`32,768` rows × `128` FP16): 20-`SHFL` FWHT = `25.7 us` (`20 SHFL`) vs 4-`HMMA` `H_16/4` + `I_2 ⊗ H_8` = **`11.4 us` (`2.25×` faster, `4 HMMA`, `0 SHFL`, `0 B` SMEM, `0` barriers, `max_abs_diff = 3.91e-3`)**.
  - `packet_of` (`col ^ (row & 7)`) for 128 B (`8 uint4` cols) is verified `1-way` (`4/4` waves); `64 KiB + 1024 B reserved <= 100 KiB` fits `sm_89` SMEM (`1 CTA/SM`, `0` spills).
- **Falsifier:** For small $N \le 256$ inside a warp-fused RMSNorm kernel where `mma` fragment packing adds register pressure (decode register cap `<= 64`), an 8-step register/shuffle butterfly can remain lighter if `mio_throttle <= 8%`.

## Pitfalls
- Forgetting `+1024 B` reserved SMEM per CTA on `sm_89+` when requesting `> 48 KiB` dynamic SMEM causes `cudaFuncSetAttribute` occupancy drops or launch failures near `99 KiB`.
