# `smem-bank-conflict-cookbook-scan-transpose-64b-and-byte-pack`

- **Op:** `cuda.kernel`
- **Bottleneck:** `smem-bank-conflict`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Four non-GEMM SMEM conflict eliminations verified on `sm_89`: Blelloch scan `CONFLICT_FREE_OFFSET(n) = n + (n >> 5)` cuts `909,568 -> 0` conflicts (`-45.5%` wavefronts), 32-bit transpose `+1` pad or `sm[y][x ^ y]` XOR accelerates `5.93x` (`58.24 -> 9.82 us`, `4.32M -> 0` BC), 64-bit `sm[16][17]` (`+8 B`) accelerates `5.33x` (`62.14 -> 11.65 us`, `4.18M -> 0` BC), and packing `LDS.S8` -> `LDS.32 + __dp4a` speeds up `3.17x` (`28.22 -> 8.90 us`).

## Mechanism & Math
Every SMEM bank is `4 B` wide (`32` banks = `128 B` period). Non-GEMM kernels hit four distinct bank-conflict patterns, each with an exact closed-form cure:

1. **Prefix-Sum (Blelloch Scan) & Power-of-2 Stride Tree Reductions:**
   - At tree level `offset = 2^k`, lane `i` accesses `sm[offset * (2 * i + 1) - 1]`. Because `gcd(2 * offset, 32) = min(2 * offset, 32)`, stride-2 causes 2-way, stride-4 causes 4-way, ..., up to **16-way conflicts**.
   - **Fix (`CONFLICT_FREE_OFFSET`):** Insert 1 padding word every 32 words:
     ```cpp
     __device__ __forceinline__ uint32_t cfo(uint32_t n) {
         return n + (n >> 5u);              // N <= 1024; for N > 1024 use n + (n >> 5u) + (n >> 10u)
     }
     // Allocate: __shared__ float sm[N + (N >> 5u)];
     ```
     Every multiple of 32 advances by `33 = 1 (mod 32)` banks, mapping all 32 lanes onto distinct banks at every power-of-2 tree stride (`0` LD BC, `0` ST BC).
   - **Zero-SMEM alternative (`<= 32` elems or warp-level stage):** Replace the bottom 5 tree levels completely with `__shfl_up_sync` / `__shfl_xor_sync` (`0` SMEM, `0` conflicts, `0` `__syncthreads()`).

2. **32-Bit 2D Transpose & Column Gather (`float` / `int32_t` `sm[32][32]`):**
   - Row write `sm[y][x]` hits 32 distinct banks (`0` BC), but column read `sm[x][y]` steps by `32` words (`0 mod 32`) -> **32-way conflict (`sh_exc = 32.0w`, `MIO = 85.7x`)**.
   - **Fix A (`+4 B` odd-word pad):** `__shared__ float sm[32][33];` -> stride `33 = 1 (mod 32)` (`0` BC, costs `+128 B` SMEM).
   - **Fix B (`0 B` extra SMEM XOR swizzle):** Keep `__shared__ float sm[32][32];`, write `sm[y][x ^ y]`, read `sm[x][y ^ x]` -> `0` BC, identical speed to `+1` pad (`9.86 vs 9.82 us`), strictly preferred near SMEM occupancy cliffs!

3. **64-Bit (`double` / `int64_t` / `float2`) 2-Phase Bank Mapping:**
   - Each 64-bit access spans **2 consecutive 32-bit banks**, so 16 threads saturate all 32 banks in 1 cycle (`LDS.64`/`STS.64` baseline is `nway = 2.0w` = `0` conflicts).
   - A `16 x 16` (`128 B/row`) tile causes every half-warp column read `sm[x][y]` to hit the same 2 banks `16` times (`sh_exc = 32.0w`, `4.18M` BC!).
   - **Fix:** Pad by an **odd** number of 64-bit elements (`+1` elem = `+8 B = +2` banks -> `__shared__ uint64_t sm[16][17];`, stride `34 = 2 mod 32`, `gcd(2, 32)/2 = 1` -> `0` BC), or XOR `sm[y][x ^ y]`. **Trap:** Padding a 64-bit tile by `+2` (`+16 B`) or `+4` (`+32 B`) elements leaves **2-way / 4-way conflicts**!

4. **Byte-Wide (`int8_t` / `uint8_t`) `LDS.S8` / `STS.U8` -> Packed `LDS.32` / `LDS.128`:**
   - Reading individual bytes emits `LDS.S8`/`LDS.U8` (flagged by `gpu_diag.py audit` `AUDIT_SMEM_BYTE_WIDE_ACCESS` and `BAN-11`): adjacent lanes reading distinct byte offsets inside the same 4-byte word suffer up to 4-way sub-word serialization, and even conflict-free stride-4 byte reads issue **4x as many SMEM instructions and shared wavefronts** as a packed 32-bit word load.
   - **Fix:** Store and load `4 x int8` as `uint32_t` (`LDS.32` + `__dp4a` / `__byte_perm` `PRMT`) or `16 x int8` as `uint4` (`LDS.128`). For `<= 16`-entry LUTs, keep the table in warp registers (`__shfl_sync` / `PRMT`); for `64..256`-entry LUTs, widen to `__shared__ int32_t lut[256]` (`LDS.32`, `0` sub-word conflicts; broadcast hits to the same word cost `0` conflicts).

## Actionable Rule
1. **Scan / tree reduction:** Wrap indices in `cfo(n) = n + (n >> 5u)` (or replace inner 5 stages with `__shfl_up_sync`/`__shfl_xor_sync`).
2. **32-bit 2D tile:** Use `sm[y][x ^ y]` (`0 B` overhead) or `sm[32][33]` (`+4 B` pad); never leave power-of-2 `32`-word row strides for column reads.
3. **64-bit 2D tile:** Pad by **`+1` element (`+8 B`, odd multiple)** -> `sm[16][17]` or XOR `sm[y][x ^ y]`; never pad by `+2` or `+4` 64-bit elements.
4. **Byte SMEM / LUTs:** Eliminate every `LDS.S8`/`LDS.U8`/`STS.U8` by packing `uint32_t` (`LDS.32`) or `uint4` (`LDS.128`), or promoting `256`-entry LUTs to `int32_t[256]`.

## Verification & Falsifier
- **Live RTX 4060 Ti (`sm_89 @ 2535 MHz`, `256t`, NCU + `sass-conflicts`) proof:**
  - **Blelloch scan (`512` floats):** `k_scan_naive` (`33.54 us`, `583,168` LD BC, `326,400` ST BC, `1,998,112` wavefronts) -> `k_scan_cfo` (`31.26 us`, **`0` LD BC, `0` ST BC**, `1,088,544` wavefronts, `-45.5%`).
  - **32-bit `32x32` transpose:** `k_transpose_naive` (`58.24 us`, `4,317,184` LD BC, `32.0w`, `MIO = 85.68x`) -> `k_transpose_pad1` (`9.82 us`, **`5.93x`**, `0` BC) and `k_transpose_xor` (`9.86 us`, **`5.91x`**, `0` BC, `0 B` extra SMEM).
  - **64-bit `16x16` transpose:** `k_u64_transpose_naive` (`62.14 us`, `4,177,920` LD BC, `sh_exc = 32.0w`) -> `k_u64_transpose_pad1` (`11.65 us`, **`5.33x`**, **`0` BC**, clean `nway = 2.0w` baseline).
  - **Byte-wide vs packed 32-bit SMEM:** `k_smem_byte_lds_s8` (`28.22 us`, `1,114,112` LD wavefronts) -> `k_smem_packed_lds32` (`8.90 us`, **`3.17x`**, `278,528` LD wavefronts, `4.0x` reduction).
- **Falsifier:** Confirm `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum == 0` and `..._op_st.sum == 0` in `ncu`, plus `0` `LDS.S8`/`LDS.U8`/`STS.U8` in `gpu_diag.py audit`.

## Pitfalls
- Forgetting to widen the `__shared__` declaration when adding `cfo(n)` (`sm[N + (N >> 5)]`, not `sm[N]`) causes out-of-bounds SMEM corruption caught by `compute-sanitizer --tool memcheck`.
- Applying `+1` element padding (`+4 B`) to a tile accessed via `float4` (`LDS.128`/`STS.128`) breaks 16-byte alignment and triggers `CUDA_ERROR_MISALIGNED_ADDRESS` — use `+4` floats (`+16 B`) or `Swizzle<B, 4, 3>` for 128-bit accesses.
