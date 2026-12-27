# `moe-monolithic-4kib-expert-block-and-gate-up-vs-down-fusion`

- **Op:** `moe.storage-layout`
- **Bottleneck:** `io-bandwidth`
- **Backend:** `any`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Fuse SwiGLU `gate_proj + up_proj` into one matrix (`w13`) while keeping `down_proj` mathematically separate across `SiLU(gate) * up`, and lay out all tensors + scales of each cold MoE expert as a single contiguous `4096 B`-aligned monolithic block on disk/RAM — cutting random incompressible `O_DIRECT` NVMe fetch latency by `2.69x–2.72x` for `100 KiB` sub-4b experts and `1.64x–2.15x` for `388 KiB` experts.

## Mechanism & Math
1. **Why `gate + up` fuses mathematically while `down` cannot:**
   A gated SwiGLU MoE expert computes $y = W_{\text{down}}\,\big(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big)$. Because $W_{\text{gate}}$ and $W_{\text{up}}$ share the identical input activation $x \in \mathbb{R}^{K}$, stacking them row-wise as $W_{13} = [W_{\text{gate}};\; W_{\text{up}}] \in \mathbb{R}^{2 N_{\text{half}} \times K}$ halves activation reads, scale loads, and kernel launches. In contrast, $W_{\text{down}}$ consumes the post-nonlinearity vector $\text{SiLU}(g) \odot u \in \mathbb{R}^{N_{\text{half}}}$, so it cannot be merged into the same GEMM without breaking the nonlinearity boundary.
2. **Why one contiguous `4096 B`-aligned expert block beats split tensor pools on NVMe/DMA:**
   Storing `[all gate_proj] | [all up_proj] | [all down_proj] | [all scales]` in separate file pools forces `3` to `4` disjoint random `pread()` / `io_uring` / PCIe DMA transactions per expert miss (including a tiny `4 KiB` scale read that pays full SSD random-read latency). Packing each expert as **one contiguous `4096 B`-aligned blob** (`[w_gate_up, w_down, scales_gate_up, scales_down]` with one `format_id` per expert block and aligned `N_pad = align_up(N, 16)`, `K_pad = align_up(K, 128)`) collapses `3–4` random seeks into **1 single aligned `O_DIRECT` / DMA transfer**, eliminating per-request I/O latency overhead on small-to-medium quantized experts.

## Actionable Rule
1. Fuse `gate_proj` and `up_proj` into a single `w13` (`[2 * N_half, K]`) matrix in canonical `[gate; up]` (or documented interleaved) order; keep `down_proj` as a separate 2D matrix descriptor (`MatSpan`) inside the same expert block.
2. Store each MoE expert contiguously on a `4096 B` boundary (weights back-to-back, followed by compact row/group scales back-to-back, padded to a `4096 B` multiple) so one `pread` / `cudaMemcpyAsync` loads the entire expert into pinned staging or VRAM.
3. Keep non-expert layer weights (attention projections, norms) in a separate per-layer resident block so cold expert eviction never fragments resident attention weights.

## Verification & Falsifier
- **Independent interleaved `O_DIRECT` NVMe verification (incompressible PRNG payload on `/dev/nvme0n1p2`, `4096 B`-aligned `posix_memalign`, `256` random reads, order-rotated A/B/C per read):**
  - **`100 KiB` expert (sub-4b quantized MoE):** `1x` monolithic `pread` = **`136.69 us/exp`** (`0.70 GB/s`) vs `3x` split (`gate_up|down|scales`) = **`371.41 us/exp` (`2.72x` slower)** vs `4x` split (`gate|up|down|scales`) = **`367.43 us/exp` (`2.69x` slower)**.
  - **`388 KiB` expert (4–6b quantized MoE):** `1x` monolithic = **`202.91 us/exp`** (`1.82 GB/s`) vs `3x` split = **`332.72 us/exp` (`1.64x` slower)** vs `4x` split = **`436.37 us/exp` (`2.15x` slower)**.
  - **`1.54 MiB` large expert:** `1x` monolithic (`3917.6 us`) vs `3x` split (`3865.7 us`, `0.99x`) vs `4x` split (`4605.2 us`, `1.18x` slower) — confirms that once per-tensor I/O exceeds `>= 512 KiB`, NVMe throughput dominates `QD=1` `1x` vs `3x`, while `4x` unfused still pays `+18%`.
- **Falsifier:** For huge uncompressed experts (`>= 2 MiB` per tensor) streamed with high `io_uring` queue depth (`QD >= 32`) where `gate_up` and `down` are pipelined across distinct CUDA streams, measure whether overlapping `down` fetch with `gate_up` compute beats single-block fetch; if latency is lower, keep 2 contiguous sub-blocks (`gate_up+scales`, `down+scales`) aligned to `4096 B`.

## Pitfalls
- Benchmarking storage layouts with zero-filled or `memset`-constant buffers on `btrfs compress=zstd` compresses `100 MiB` down to kilobytes and produces bogus `>20 GB/s` RAM-like numbers; always test with incompressible PRNG bytes and verify `findmnt`.
- Silently falling back to `BF16` when a checkpoint stores MoE weights as a stacked 3D tensor (`layers.{l}.mlp.experts.gate_up_proj` `[E, 2*N_half, K]` or `[E, K, 2*N_half]`) instead of 2D per-expert tensors bloats VRAM/disk by `4x–8x`; explicitly parse both 2D and 3D layouts and fail closed on unknown tensor shapes.
