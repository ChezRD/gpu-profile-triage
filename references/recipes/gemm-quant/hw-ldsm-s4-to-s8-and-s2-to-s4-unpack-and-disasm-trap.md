# `hw-ldsm-s4-to-s8-and-s2-to-s4-unpack-and-disasm-trap`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `kb`
- **Hook:** Hardware `LDSM` sub-byte unpacking (`ldmatrix.sync.aligned.m8n16.x{2,4}.shared.s8.s4` on `sm_90a+`, or in-place ELF cubin bitfield patch on `LDSM.16.MT88.{2,4}` opcode `0x83b` for `sm_75..sm_89`) eliminates 100% of ALU dequantization in symmetric signed `W4A8` (`146.89 TOPS`, `+10.2%` vs SW `LOP3`, `89.5%` of `164T` peak on `sm_89`) and `W2A4` (`250.39 TOPS`, `1.96x` `W8A8`), but `nvdisasm 13.4` silently drops the patched `0x83b` instruction so SASS audits must run pre-patch.

## Mechanism & Math
In symmetric signed low-bit quantized GEMM (`W4A8` with `IMMA.16832.S8`, or `W2A4` with `IMMA.16864.S4`), software unpacking via `LOP3 + IADD + LOP3` consumes ~`65` extra ALU instructions per K-tile and competes for register/issue slots. NVIDIA Tensor Core GPUs (`sm >= 75`) contain hardware sign-extending sub-byte unpackers directly inside the `LDSM` shared-to-register matrix load unit:
- **Native PTX (`sm_90a+`, CUDA `>= 13.4`):** `ldmatrix.sync.aligned.m8n16.x{2,4}.shared.s8.s4` unpacks 4-bit signed integers from SMEM straight into `int8` register fragments in `IMMA` B-operand layout.
- **In-place ELF cubin patch (`sm_75..sm_89`):** emit `ldmatrix.sync.aligned.m8n8.x{2,4}.trans.shared.b16` (`LDSM.16.MT88.{2,4}`, 12-bit opcode `0x83b` with upper-64-bit `format_mask = (7<<11)|(7<<14)` matching `(1<<14)` and `matrix_count_log2 ∈ {1, 2}`), then rewrite those 6 format bits in-place (preserving ELF size):
  - **`S4 -> S8`:** `(2 << 11) | (2 << 14)` — unpacks `16 × int4` (`8 B`) into `16 × int8` (`16 B`) two's-complement sign-extended in `IMMA.16832.S8` B-operand layout (`N=16 × K=32` in one `LDSM.x4`!).
  - **`S2 -> S4`:** `(4 << 11) | (3 << 14)` — unpacks `32 × int2` (`8 B`) into `32 × int4` (`16 B`) two's-complement sign-extended in `IMMA.16864.S4` B-operand layout (`N=16 × K=64` in one `LDSM.x4`!).
- **Silicon measurements (`sm_89`, `2535 MHz`, `4096^3`, cold DRAM `RING=6`, `0 B STACK`, `4x compute-sanitizer PASS`, `FP64 cos=1.0000000000`, `max_abs=0.0`):**
  - `W8A8` baseline (`LDSM.16.M88.4`): `127.56 TOPS` (`125 regs`, `368 SASS`).
  - `W4A8` SW `LOP3`: `133.26 TOPS` (`118 regs`, `496 SASS`, `89 LOP3`).
  - `W4A8` HW `LDSM S4->S8`: **`146.89 TOPS`** (`128 regs`, `368 SASS`, `28 LOP3`, **`+10.2%` vs SW `LOP3`**, **`+15.2%` vs `W8A8`**, `89.5%` of `164T` peak, half SMEM footprint for weights, zero repacking).
  - `W2A4` HW `LDSM S2->S4`: **`250.39 TOPS`** (`125 regs`, `376 SASS`, **`1.96×` vs `W8A8`**, `76.3%` of `328T` INT4 peak).

## Actionable Rule
1. Use native PTX `ldmatrix.sync.aligned.m8n16.x{2,4}.shared.s8.s4` on `sm_90a+` (CUDA `>= 13.4`) and gated in-place `0x83b` ELF patching on `sm_75..sm_89` for symmetric signed (`has_zero_point == false`) `W4A8` and `W2A4` GEMMs.
2. **Run all SASS audits (`spills`, `kloop_sass`, `sass-verify`) BEFORE applying the `0x83b` patch** — `nvdisasm 13.4` (`--emit-json`) silently omits the patched `0x83b` instruction on `sm_89` (`exit 0`, address disappears from JSON).
3. Gate every patched cubin behind a 1-warp startup self-test verifying exact lane output (`0x76543210, 0xFEDCBA98` -> `lane0: 0x03020100, lane2: 0xfbfaf9f8`) with automatic fallback to SW `LOP3` if an unknown driver/arch rejects the encoding.

## Pitfalls & Falsifiers
- **Asymmetric zero-points:** Hardware `LDSM` sign-extension only handles symmetric signed two's-complement (`has_zero_point == false`). Use SW `uint_to_int` when dynamic zero-points are required.
- **Transposed placeholder collision:** Reserve `.trans` `LDSM.16.MT88` strictly for dequantized B-loads inside the kernel targeted by the patcher so unrelated transposed loads are never rewritten.
