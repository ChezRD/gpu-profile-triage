---
id: vae-tile-removal-saves-little-at-image-scale-while-tripling-peak
op: vae.decode
technique: spatial-tiling-removal-vs-peak-memory-tradeoff
bottleneck: memory-capacity
hardware: Apple Silicon unified-memory GPU (M4, 16 GB unified memory)
regime: diffusion VAE decode, B=1, 1024x1024 output (128x128 latent), low-RAM spatial tiling (512-px tiles, 8-latent overlap)
verdict: ANTI
effect: Removing VAE decode tiling cut the VAE segment by 43.7% (11.41 -> 6.40 s) but saved only 0.98% end-to-end (643.10 -> 636.77 s, VAE share 1.77%) while tripling GPU peak memory from 5.99 -> 16.44 GB (+174%, exceeding 16 GB physical RAM, +227 MB swap) and breaking bit-exact RGB (PSNR 53.81 dB, 1.56% pixels |diff| > 1).
model-scope: diffusion VAE decoders operating under unified-memory / VRAM capacity constraints
preconditions: spatial tiling is active (tile count > 1, e.g., 4 tiles at 1024x1024 or 9 tiles at 1328x1328); VAE decode represents a small share of end-to-end generation time (<5%); physical memory lacks headroom for full-resolution untiled decoder activations
failure-modes: optimizing based on isolated segment speedup (-43.7%) while ignoring Amdahl dilution (-0.98% e2e); disabling tiling without verifying untiled activation peak fits physical RAM; assuming untiled and tiled VAE decode are bit-exact despite changed convolution/blending accumulation order; benchmarking at 512x512 where latent fits 1 tile and tiling short-circuits
---

## Hardware & Mathematical Mechanism

Spatial VAE tiling splits a large latent tensor (e.g., $128\times 128$ latent -> $1024\times 1024$ RGB) into overlapping sub-tiles (e.g., $64\times 64$ latent tiles with 8-latent overlap: 4 tiles at $1024^2$, 9 tiles at $1328^2$), decoding each tile sequentially with per-tile host synchronization and cosine-ramp overlap blending (decoding overlap borders twice).

Disabling tiling executes a single full-resolution `vae.decode(latent)`, removing per-tile host syncs, loop overhead, and overlap recomputation. However, three hardware/math realities turn this into a net loss at $1024^2$ on 16 GB unified memory:

1. **Amdahl dilution:** Across a 40-step diffusion rollout (643.10 s total), VAE decode is only **1.77%** of wall time (11.41 s). Cutting VAE decode by **-43.7%** (11.41 -> 6.40 s, saving 5.01 s) translates to just **-0.98%** end-to-end (643.10 -> 636.77 s).
2. **Quadratic activation memory expansion:** Tiled decode materializes decoder intermediate feature maps for one $64\times 64$ latent tile at a time (peak **5.99 GB**). Untiled decode holds all $128\times 128$ latent and upsampled decoder feature maps simultaneously, tripling peak GPU memory to **16.44 GB (+174%)** — exceeding 16 GB physical RAM and inducing **+227 MB swap**.
3. **Non-bit-exact numerics:** Removing overlap blending and changing spatial convolution/group-norm accumulation order shifts output RGB values (**PSNR 53.81 dB**, **rel-L2 0.00253**, **max diff 17/255**, **1.56% of pixels `|diff| > 1`**), failing strict bit-exact RGB gates.

| Metric ($1024\times 1024$, 40 steps, 16 GB host) | Tiled VAE (4 tiles) | Untiled VAE | Delta |
|---|---:|---:|---:|
| VAE decode segment | 11.41 s | 6.40 s | -43.7% |
| End-to-end generation | 643.10 s | 636.77 s | -0.98% |
| GPU peak memory | 5.99 GB | 16.44 GB | +174% |
| OS swap delta | 0 MB | +227 MB | paging risk |
| RGB exactness vs tiled | exact | PSNR 53.81 dB | non-exact |

## Actionable Rule

1. Check whether spatial tiling is actually active (`tile_count > 1`; at $512^2$ a single tile short-circuits the loop).
2. Compute VAE decode's end-to-end wall share ($t_{\text{VAE}} / t_{\text{total}}$) first; if $< 5\%$, skip untiling entirely because Amdahl dilution caps any possible gain below noise/risk thresholds.
3. Never disable spatial tiling unless the full-resolution untiled activation footprint fits comfortably inside physical GPU/unified RAM with zero swapouts.
4. Re-consider untiling (or overlap-free chunked decoding) only when tile count grows large ($\ge 9$ tiles, e.g., $1328^2$+) **and** peak memory remains safely within physical RAM headroom.

## Verification & Falsifier

- Measure paired end-to-end latency alongside peak GPU memory allocation and OS swap delta (never segment time alone).
- Diff decoded RGB pixel-by-pixel against the tiled reference to document exactness vs PSNR/rel-L2 trade-offs before admitting any tiling change.

## Pitfalls

- Celebrating a 40%+ microbenchmark/segment speedup that represents $< 1\%$ end-to-end while pushing a 16 GB host over its physical memory cliff.
- Assuming higher resolution automatically improves the untiling trade-off: denoising cost grows simultaneously with resolution, and untiled VAE activations scale with pixel area $H \times W$, rapidly exhausting physical RAM.
- Measuring VAE overhead at $512\times 512$ where tiling is inactive produces a false baseline for $1024\times 1024+$ workloads.
