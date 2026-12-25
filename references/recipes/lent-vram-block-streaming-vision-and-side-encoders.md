# `lent-vram-block-streaming-vision-and-side-encoders`

- **Op:** `multimodal.vision-offload`
- **Bottleneck:** `vram-capacity`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Keeping an intermittent multimodal encoder (`ViT`/`mmproj`, `~0.8–2 GiB`) permanently pinned in VRAM steals thousands of MoE expert slots or tens of thousands of KV context tokens on 16–24 GB GPUs, while running it on CPU takes `~4.5 s/img`; borrowing the tail of the GPU pool (`~32 MiB` = 1 block) to stream `mmap`'d ViT blocks over PCIe achieves **`0.00 GiB` permanent VRAM** and **`~225 ms/img`** (`20×` faster than CPU, `cos = 0.9991`).

## Mechanism & Math
1. **Why permanent residency and CPU fallback are both suboptimal on consumer GPUs:**
   - A vision or audio encoder runs **once per attached image/clip**, never during the autoregressive text decode loop (`0%` of decode steps).
   - Pinning `~830 MiB` of BF16 ViT weights in VRAM permanently removes `~830 MiB` from the KV cache or MoE expert cache (costing tens of thousands of context tokens or hundreds/thousands of expert slots on a 16–24 GB card).
   - Offloading the ViT completely to host CPU frees VRAM (e.g., `262K -> 344K` context), but even 48 server cores take `~4.5 s` per new image — breaking interactive multimodal latency.
2. **Lent-VRAM 1-block streaming math:**
   - Keep `mmproj` weights memory-mapped in host RAM (`0.00 GiB` permanent GPU allocation).
   - When an image arrives during prompt ingestion, borrow a small contiguous slice at the **tail** of the GPU workspace/expert pool (`~32 MiB`, enough for 1 transformer block plus activations).
   - Stream 1 ViT block at a time over PCIe (`829 MiB / 13 GB/s ≈ 64 ms` over PCIe 3.0 ×16, or `~32 ms` over PCIe 4.0 ×16), execute native GPU BF16/FP16 GEMMs (`~160 ms` total compute -> **`~224 ms/img`** end-to-end), and immediately restore any temporarily evicted expert slots from host copies before decode starts.

## Actionable Rule
1. **Use lent-VRAM block streaming for any intermittent side encoder** (vision tower, audio encoder, projector) that does not run during token decode and whose single transformer block fits inside the GPU scratch/cache pool tail (`~32–64 MiB`).
2. **Avoid `cudaMalloc`/`cudaFree` per image:** Borrow an already-allocated tail slice of the GPU memory pool (tracking dirty expert slot IDs for deterministic host restore) so multimodal requests never fragment the CUDA allocator or trigger OOM near `95%+` VRAM utilization.
3. **Fallback cleanly across compute capabilities:** Use native BF16 GEMMs on `sm_80+` and automatic FP16 fallback on `sm_70`/`sm_75`, verifying image-embedding cosine (`>= 0.999`) and OCR/spatial recall against the BF16 reference.

## Verification & Falsifier
- **Evidence:**
  - `829.1 MiB` (`333` tensors) BF16 ViT + linear projector (`384×384`, `144` merged tokens):
    - CPU offload (48 cores): `~4,500 ms` per new image (frees VRAM for `262K -> 344K` context).
    - **Lent-VRAM 1-block (`~32 MiB`) streaming on 1× 24 GB GPU (`PCIe 3.0`):** **`0.00 GiB` permanent vision VRAM**, **`224.4–224.8 ms/img`** (`~20×` faster than CPU; analytical PCIe transfer floor `829 MiB / 13 GB/s ≈ 64 ms` + `~160 ms` GPU compute), `cosine = 0.999093`, `RMS = 0.002902` vs. BF16 reference, `100%` verbatim receipt OCR and 4-quadrant 3D M-RoPE spatial recall at full `262,144` context (`22.37 / 23.56 GiB` VRAM, all `6,200` MoE expert slots preserved).
- **Falsifier:** Measure (a) permanent VRAM delta when idle (`must be 0 B`), (b) per-image encode latency vs. PCIe transfer ceiling `W_vit / BW_pcie`, (c) expert-slot restore overhead before token 1, and (d) embedding cosine vs. resident reference. Keep the encoder resident only when idle VRAM has ample headroom (`> 2× W_vit` free at max context) or when images arrive at high frame rates (`> 5 img/s`).

## Pitfalls
- Forgetting to mark borrowed tail expert slots as evicted (or restoring them lazily on the critical decode path instead of immediately after image encoding) silently corrupts resident MoE lookups or stalls the first decode token.
- Calling `cudaMalloc` for temporary vision buffers when KV + MoE cache already occupies `> 95%` of VRAM causes sporadic OOM crashes on long-context multimodal turns.
