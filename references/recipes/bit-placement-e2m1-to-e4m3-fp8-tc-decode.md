# `bit-placement-e2m1-to-e4m3-fp8-tc-decode`

- **Op:** `attention.decode`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** On Hopper (`sm_90`) where FP8 Tensor Cores run full rate without native FP4 TC, converting 4-bit E2M1 KV codes to FP8 E4M3 via 5 register-only bitwise ops (`SHF` + `LOP3.LUT`) cuts decode instructions `6.42 -> 4.03` insts/B (`1.22–1.76×`); on consumer Ada (`sm_89`), where `QMMA.F32acc` is half-rate (`88.26T`) vs full-rate `IMMA.16832.S8` (`176.52T`), prefer E2M1->`int8x4` on `IMMA.S8` unless FP8 accumulation is required.

## Mechanism & Math
Every 4-bit E2M1 magnitude `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` (encoding `(s, e1, e0, m)` with bias `1`) embeds **bit-for-bit exact** into FP8 E4M3 (bias `7`) scaled by $2^{-6}$ by placing `(s, e1, e0, m)` at E4M3 bits `(7, 4, 3, 2)` (so E2M1 `0.5` becomes exact E4M3 subnormal `2^-7`, and `0` stays `0`).
Packing two 4-bit codes per byte at write time into `(bits 7,4,3,2)` (`slot L`) and `(bits 5,6,1,0)` (`slot H`) allows decoding 8 codes into two `u32` FP8 A-operand registers using only:
- `slot L`: `w & 0x9C9C9C9Cu` (`1` `LOP3`)
- `slot H`: `((w << 2) & 0x8C8C8C8Cu) | ((w >> 2) & 0x10101010u)` (`2` `SHF` + `2` `LOP3`)
Since FP8 MMA (`m16n8k32` on `sm_89`, `m64n8k32` on `sm_90`) reduces `k=32` elements per step, group E4M3 scales per **32** elements (along `d` for `K`, along `t` for `V`), start each `k32` step from a zeroed FP32 accumulator, and rescale the partial result in FP32 (`acc += partial * scale`) after the MMA (folding $2^6$ into `score_mul`).

## Actionable Rule
On `sm_89`/`sm_90` when serving 4-bit E2M1 KV caches at batch `B >= 4`: permute nibbles into `slot L/H` bit-offsets during the KV-cache write kernel, decode straight to register-A operands via `k8L`/`k8H` (`0` SMEM writeback), and execute `QK^T` (and optionally `PV`) on FP8 Tensor Cores with `k=32` E4M3 scales. On consumer `sm_89`, note that `QMMA.F32acc` (`88.26 TFLOP/s`) is half the rate of `QMMA.F16acc` / `IMMA.S8` (`176.52 TOP/s`), so check whether `B`-wide decode is compute-bound or DRAM-bound before choosing `QMMA.F32acc` over `IMMA.S8`.

## Verification & Falsifier
- Empirical probe: compiled cleanly with `18 registers`, `0 bytes stack frame`, emitting `2x SHF` + `4x LOP3.LUT` + `QMMA.16832.F32.E4M3.E4M3`.
- Empirical Hopper decode measurements confirm `1.22–1.76×` speedup over FP8 decode while cutting instruction density from `6.42 -> 4.03` insts/byte.

## Pitfalls
- Grouping scales at `k=16` instead of `k=32` cannot be applied post-MMA on a `k=32` FP8 instruction without halving `k`-step utilization.
- Incremental decode `C2` (token-axis `V` scales per 32-token page) forces re-encoding prior tokens in the active 32-token group when a new token raises the max; use word-packed `__byte_perm` or keep `V` token-wise if `B=1` write latency matters.
