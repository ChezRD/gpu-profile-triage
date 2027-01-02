# `cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook`

- **Op:** `cuda.kernel`
- **Bottleneck:** `smem-bank-conflict`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** A standalone 2-instruction `Swizzle<B, M, S>` byte-offset bijection `off ^ ((off & (((1u << B) - 1u) << (M + S))) >> S)` guarantees `0` bank conflicts simultaneously for both `128-bit` producers (`cp.async`/`STS.128`/`stmatrix`) and consumers (`LDSM.x4`/`WGMMA`) across `32 B`/`64 B`/`128 B` rows at `0 B` extra SMEM and `0` library dependencies.

## Mechanism & Math
NVIDIA SMEM exposes 32 banks of 4 bytes (`128 B` per conflict-free bank cycle). For 128-bit (`16 B = 4` banks) transactions (`cp.async`, `STS.128`, `LDS.128`, `LDSM.16.M88.4`, `stmatrix`), an 8-lane quarter-warp covers `8 x 16 B = 128 B` (all 32 banks).

The generalized `Swizzle<B, M, S>` operator XORs a `B`-bit row field starting at bit `M + S` into the `B`-bit column-atom field starting at bit `M`:

```cpp
template <uint32_t B, uint32_t M, uint32_t S>
__device__ __forceinline__ uint32_t swizzle_bms(uint32_t byte_off) {
    constexpr uint32_t kMask = ((1u << B) - 1u) << (M + S);
    return byte_off ^ ((byte_off & kMask) >> S);
}
```

Because XOR is a self-inverse bijection (`swizzle_bms(swizzle_bms(x)) == x`) that preserves every `2^M`-byte aligned atom (`M = 4` -> `16 B` atoms), **both** the producer (row-major `cp.async`/`STS.128`) and the consumer (column-strided `LDSM.16.M88.4` / `WGMMA` / `stmatrix`) stay conflict-free using the exact same formula whenever `M + S == 7` (128 B bank-wrap boundary = `2^7` bytes!):

| Row Width (`row_bytes`) | Byte-Addressed `Swizzle<B, M, S>` | Element-Addressed Equivalent (`16 B` atom `c16 = col_bytes >> 4`) | `TMA` / `WGMMA` Mode | Producer (`STS.128`/`cp.async`) | Consumer (`LDSM.x4`) |
|---|---|---|---|---|---|
| **`128 B`** (`128 int8` / `64 fp16` / `32 fp32`) | `Swizzle<3, 4, 3>` (`mask = 7 << 7`, `>> 3`) | `c16 ^ (row & 7)` (`row` bits `[2:0]`) | `SWIZZLE_128B` | `0` BC (`4.0w`) | `0` BC (`4.0w`) |
| **`64 B`** (`64 int8` / `32 fp16` / `16 fp32`) | `Swizzle<2, 4, 3>` (`mask = 3 << 7`, `>> 3`) | `c16 ^ ((row >> 1) & 3)` (`row` bits `[2:1]`) | `SWIZZLE_64B` | `0` BC (`4.0w`) | `0` BC (`4.0w`) |
| **`32 B`** (`32 int8` / `16 fp16` / `8 fp32`) | `Swizzle<1, 4, 3>` (`mask = 1 << 7`, `>> 3`) | `c16 ^ ((row >> 2) & 1)` (`row` bit `[2]`) | `SWIZZLE_32B` | `0` BC (`4.0w`) | `0` BC (`4.0w`) |
| **`256 B+`** (`K_bytes = 128 * m`) | Tile into `128 B` swizzle strips: `(strip * R * 128) + swizzle_bms<3,4,3>(r * 128 + c_in_strip)` | `c16_in_strip ^ (row & 7)` per `128 B` strip | `SWIZZLE_128B` | `0` BC (`4.0w`) | `0` BC (`4.0w`) |

**Why `M + S = 7` is the invariant:** Bit `7` of a byte offset is `128 B` (one full 32-bank cycle). Shifting bits `[7 + B - 1 : 7]` right by `S = 3` places them into bits `[4 + B - 1 : 4]` (`16 B` atom index = bank groups `0..7`). Thus every consecutive `128 B` bank cycle rotates by a unique XOR permutation:
- At `128 B/row`, `row` starts at bit `7`, so `byte_off >> 7 == row` -> `c16 ^ (row & 7)`.
- At `64 B/row`, `row` starts at bit `6`, so `byte_off >> 7 == row >> 1` -> `c16 ^ ((row >> 1) & 3)`. Using `row & 3` (bit `6`) fails because rows `0` and `1` already occupy disjoint bank halves (`0..15` vs `16..31`) — XORing them swaps halves and creates a **2-way conflict** on `LDSM.x4`!
- At `32 B/row`, `row` starts at bit `5`, so `byte_off >> 7 == row >> 2` -> `c16 ^ ((row >> 2) & 1)`.

**MMA FP32 Epilogue `sm_out` (`STS` / `STS.128` scatter -> coalesced `STG`):**
When scattering `MMA` accumulators (`8` groups `g = lane >> 2`, `4` threads `t = lane & 3`) into `float sm_out[R][C]` (`C = 64` or `128` floats = `256 B` or `512 B` per row):
- Never index `col ^ (((r >> 1) & 3) << 3)` when 4-thread groups write 32-bit `STS` at stride `16` floats (`64 B` = 16 banks): `t` only covers `4` bank-groups while `g = 0..7` collides across `rm0`/`rm1` if two lanes land on the same bank modulo 32!
- **Zero-BC epilogue recipe:** Either (a) pack 2/4 adjacent columns per lane into `float2`/`float4` (`STS.64`/`STS.128`) and address with `swizzle_bms<3, 4, 3>(row * 128 + col_bytes)` inside `32`-float (`128 B`) strips, OR (b) for scalar 32-bit `float` `STS` on `C = 32 * k` columns, pad row stride by `+1` float (`sm_out[R][C + 1]`, `+4 B` when `STS.32`) or swizzle with `col ^ ((row & 7) << 2)` (shifting by 4 banks per row, `0` BC for 8-row `g = 0..7` scatters AND `0` BC for 32-lane row-major `LDS.32` coalesced drains!).

## Actionable Rule
1. Align the SMEM tile base to `alignas(128)` (`__shared__ alignas(128) uint8_t sm[...]`), pick `Swizzle<B, 4, 3>` from the table by `row_bytes` (`B = 3` for `128 B`, `2` for `64 B`, `1` for `32 B`), and apply `swizzle_bms<B, 4, 3>(byte_off)` to **both** write and read byte offsets.
2. When `row_bytes > 128` (e.g. `256 B` or `512 B` FP32/FP16 tiles), split the tile into `128 B` column strips and apply `Swizzle<3, 4, 3>` within each strip rather than increasing `B > 3`.
3. For MMA epilogues writing 32-bit `float` into `sm_out`, use `col ^ ((row & 7) << 2)` (or `sm_out[R][C + 1]` `+4 B` pad) and verify both `STS` and `LDS` with `gpu_diag.py faial --mode bc` + `sass-conflicts`.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`) NCU + `sass-conflicts` proof (`k_cute_swizzle333_ldsm`):**
  - `Swizzle<3, 4, 3>` (`byte_off ^ ((byte_off & (7u << 7)) >> 3)`) on `uint8_t sm[64 * 128]` with `STS.128` write + 4x `LDSM.16.M88.4` read achieved **`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum = 0`**, **`..._op_st.sum = 0`**, `sh_exc = 0`, and clean `nway = 4.0w` baseline on every `STS.128` and `LDSM.16.M88.4`.
- **Falsifier:** If `sm` is not `128 B`-aligned (e.g. placed after an unaligned `__shared__` array without `alignas(128)`), the lower 7 address bits do not match `byte_off` and `swizzle_bms` will suffer silent 2-way/4-way conflicts in `ncu`.

## Pitfalls
- Applying `Swizzle<B, M, S>` to **element indices** instead of **byte offsets** without adjusting `M` and `S` (for `fp16` `2 B` elements, `16 B` atoms have `M = 3`, so `Swizzle<3, 3, 3>`; for `uint32_t` `4 B` elements, `M = 2`, so `Swizzle<3, 2, 3>`; for byte offsets, `M = 4`, so `Swizzle<3, 4, 3>`). Always verify `M + S + log2(sizeof(T)) == 7`!
- Using `swizzle_bms` inside a loop with a runtime-varying base offset instead of precomputing `const uint32_t swz_off = swizzle_bms<B, 4, 3>(...)` outside the K-loop wastes `LOP3` + `SHF` ALU instructions on every iteration.
