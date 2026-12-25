# `sts128-fp32-tile-padding-trap-and-xor-swizzle`

- **Op:** `cuda.kernel`
- **Bottleneck:** `smem-bank-conflict`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `core`
- **Hook:** Padding a 2D `float` SMEM tile (`float[R][128 + pad]`) by `+8` or `+16` floats (`+32 B` / `+64 B`) still suffers **2-way and 4-way `STS.128`/`LDS.128` bank conflicts** across rows; only `+4` floats (`+16 B`) or zero-overhead `col4 ^ (row & 7)` XOR-swizzle achieves 0 conflicts.

## Mechanism & Math
On NVIDIA SM architectures (`sm_75..sm_120a`), SMEM has 32 banks of 4 bytes (128 bytes per bank cycle), and a 128-bit SMEM instruction (`STS.128` / `LDS.128` / `LDSM.16.M88.4`) accesses **4 consecutive 32-bit banks per thread**, so 8 threads form a 128-byte wavefront. When developers port `+8` or `+16` element row padding from 16-bit (`__half`/`__nv_bfloat16`, where `+8` elements = `+16 B` = `4` banks) onto 32-bit `float` tiles (`sm_ds[16][128 + pad]`):
- `pad = 0` (`512 B/row` = `128 banks = 0 mod 32`): 8-row column access hits the same 4 banks -> **8-way conflict**.
- `pad = 16` floats (`576 B/row` = `144 banks = 16 mod 32`): every 2 rows shift by `32` banks (`0 mod 32`), so rows `{0, 2, 4, 6}` collide -> **4-way conflict**.
- `pad = 8` floats (`544 B/row` = `136 banks = 8 mod 32`): every 4 rows shift by `32` banks, so rows `{0, 4}` collide -> **2-way conflict**.
- **`pad = 4` floats (`528 B/row` = `132 banks = 4 mod 32`) or `XOR-swizzle` (`col_f4 ^ (row & 7)` at `pad = 0`)**: consecutive rows shift by `4` banks (`4 x 8 = 32` distinct banks across an 8-row wavefront) -> **1-way (0 conflicts)**, with XOR-swizzle spending **0 extra SMEM bytes** (`8,192 B` vs `8,448 B` for `16 x 128` floats).

## Actionable Rule
1. Never pad 32-bit `float` 2D SMEM tiles by `+8`, `+16`, or `+32` floats when using `STS.128`/`LDS.128`.
2. Either pad by **`+4` floats (`+16 B`)** (an odd multiple of 16 bytes) or apply 16-byte XOR swizzle `col_f4 ^ (row & 7)` (`col_f4 = byte_col >> 4`) at zero SMEM overhead.
3. Verify `0` bank conflicts statically with `faial-bc` / `z3-layout` before running `ncu`.

## Verification & Falsifier
- Probe 4A 8-row `STS.128` wavefront simulation: `pad=0 -> 8-way`, `pad=16 floats -> 4-way`, `pad=8 floats -> 2-way`, `pad=4 floats -> 1-way`, `XOR-swizzle(pad=0) -> 1-way`.
- `probe_sts128_swizzle` compiled on `sm_89`: emits `STS.128`/`LDS.128`, `42` regs, `8,192 B` SMEM, `0 B` stack.
- **Falsifier:** `ncu` metrics `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` and `..._op_ld.sum` must equal `0` across all warps; any nonzero value indicates a misaligned base pointer or wrong swizzle mask width (`& 7` vs `& 3`).

## Pitfalls
- Using `XOR-swizzle` with `& 7` on rows while a sub-tile only has width `< 8` 16B chunks (`< 128 B`) aliases out-of-bounds or collides; match the XOR mask width to `min(8, row_16b_chunks)`.
- Leaving `+16` float padding in a tile inside a tight `<= 48 KB` SMEM budget wastes `1 KB` per `[16][128]` tile and can trigger a `2 -> 1 CTA/SM` occupancy cliff.
