# `strided-2bit-half2-pmcgx-and-kv8-lsb-e5m3-steganography`

- **Op:** `gemv.quant`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Two verified low-bit packing wins and one SMEM-vs-ALU tradeoff on `sm_89 @ 2535 MHz`: strided `2i / 16+2i` 2-bit `{-3,-1,+1,+3}` -> `half2` unpack achieves **`1.685×`** (`0` errs, `REG:17`), `KV8` LSB `E5M3` scale steganography preserves exact `128 B` alignment (**`1.031×`**, `-3.0%` DRAM at `251 GB/s`, `0/256` errs), and zero-LUT `PMCGX_F16` Gaussian decoding saves `4 KiB` SMEM at **`0.708×`** compute speed (`+41%` ALU).

## Mechanism & Math
1. **Strided-interleaved 2-bit `half2` odd-integer decode (`{-3, -1, +1, +3}`):**
   - Store element `2i` at bit `2i` (low halfword) and element `2i+1` at bit `16 + 2i` (high halfword) of a `uint32_t`. For compile-time unrolled `sh = 2 * i`:
     ```cpp
     uint32_t b = ((sh ? (wd >> (sh - 1)) : (wd << 1)) & 0x00060006u) | 0x64006400u;
     __half2 wv = __hsub2(*reinterpret_cast<const __half2*>(&b), __float2half2_rn(1027.0f));
     ```
   - Both 2-bit codes land simultaneously at bits `[2:1]` and `[18:17]` (`2 * q` inside FP16 `[1024, 2048)` where `ULP = 1.0`), producing exact `2*q - 3 ∈ {-3, -1, +1, +3}` in 4 ALU/`HADD2` ops with zero `PRMT`, zero `I2F`, and zero `HMUL2` (fold `0.5` into the group FP16 scale once).
2. **`KV8` zero-metadata-byte `E5M3` scale steganography (`128 B` vs `132 B` AoS):**
   - Storing a separate FP32 scale turns a 128-element `int8` KV row into `132 B`, breaking 128 B cache-line alignment. Instead, encode an 8-bit `E5M3` scale `c` into the LSB of the first 8 `int8` elements (quantize against `amax / 126.0f` so clamping at `±127` never flips parity of `b = 0`):
     ```cpp
     uint32_t hi = ((w0 & 0x01010101u) * 0x08040201u) >> 24;
     uint32_t lo = ((w1 & 0x01010101u) * 0x08040201u) >> 24;
     uint32_t c  = ((hi & 15u) << 4) | (lo & 15u);
     ```
   - Recovers all 8 scale bits in 2 `IMAD`s with 0 branches and 0 side-array pointer reads at exact `128 B` row stride.
3. **`PMCGX_F16` zero-LUT bit-spliced Gaussian pair generator (`0 B` SMEM tradeoff):**
   - Maps a 12-bit trellis state directly into a near-Gaussian `half2` (`kurt = 2.884`) using `LOP3(0x6A)` (`(s * MUL) & 0x8FFF8FFF ^ 0x3B603B60`), halfword swap `PRMT(0x1032)`, and `HADD2`. Guarantees zero `NaN`/`Inf` across all 4,096 states with `0 B` SMEM, at higher ALU cost than a `4 KiB` SMEM pair-LUT.

## Actionable Rule
1. For mid-rise symmetric 2-bit draft heads or KV screens targeting `half2`, pack pairs at `(2i, 16+2i)` and decode via `((sh ? wd>>(sh-1) : wd<<1) & 0x00060006u) | 0x64006400u` - `1027.0h`.
2. For `int8` KV caches where row width is `128`, embed the 8-bit `E5M3` scale in element LSBs `0..7` (clamped to `±126` pre-parity) to keep exact `128 B` alignment and drop `3.0%` DRAM traffic.
3. Prefer a `4 KiB` SMEM LUT over `PMCGX_F16` when SMEM capacity allows; use `PMCGX_F16` strictly when freeing `4 KiB` SMEM unlocks a higher CTA/SM occupancy tier or eliminates SMEM bank-conflict stalls.

## Verification & Falsifier
- **Silicon probe (`RTX 4060 Ti sm_89 @ 2535 MHz`, `CUDA 13.5`):**
  - `head2` strided 2-bit: **`0` errors** (`65,536 × 8`), `seq = 1.9476 ms` -> **`strided = 1.1560 ms` (`1.685×`)**, both `REG:17`.
  - `KV8` `E5M3` steganography (`512K` rows, `64 MiB`): **`0 / 256` code recovery errors**, `aos132 = 0.2755 ms (251.2 GB/s)` -> **`steg128 = 0.2673 ms (251.1 GB/s, 1.031×)`**.
  - `PMCGX_F16` (`4,096` states / `8,192` elems): `nonfin = 0, mean = -0.01633, std = 1.2474, kurt = 2.884`; `smem_lut4K = 0.2755 ms (REG:11, SHARED:4096)` vs **`pmcgx = 0.3891 ms (0.708×, REG:13, SHARED:0)`**.
- **Falsifier:** For `head2`, `(wd << 1) >> sh` fails at `i = 7` (drops bit 31); for `KV8`, failing to scale by `amax / 126.0f` lets `±127` clamp corrupt parity bit `0`.

## Pitfalls
- Applying `KV8` LSB steganography to `int8` rows already stored as SoA `data[N][128]` + `fp16[N]` saves only `1.5%` bytes while adding ~0.1–0.3% parity noise to elements `0..7` — always verify attention KL on your model.
- Treating `PMCGX_F16` as universally faster than an SMEM LUT without measuring ALU saturation loses `29%` in compute-bound loops.
