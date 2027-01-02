---
id: xe1-opencl-dp4a-lowering-sat-free-auto-vec-and-swar-i4-unpack
op: gemm.projection
technique: opencl-dp4a-packed-sat-free-and-swar-u4xs8-zero-point-bias
bottleneck: compute-bound
hardware: Intel Arc A750 / Alchemist DG2 (acm-g10, Xe1, OpenCL 3.0 NEO / IGC 26.44, cl_khr_integer_dot_product)
regime: OpenCL INT8/INT4 quantized dot products (`dot_acc_sat`, `dot_4x8packed_*`, manual `char4`), small-`M` decode GEMV, and non-transposed `int8` KV attention
verdict: WIN
effect: On DG2 IGC 26.44, `dot_acc_sat(char4,char4,int)`, `dot_acc_sat_4x8packed_ss_int`, `acc += dot_4x8packed_ss_int`, and manual `char4` dot products all compile to identical `dp4a` counts with `0.0%` saturation overhead (`0.412 ms` sat vs `0.412 ms` unsat; pure-loop peak `37.79 TOPS` at 1-acc / `36.50 TOPS` at 4-acc); SWAR `u4xs8` nibble unpacking (`w & 0x0F0F0F0Fu` + `dot_4x8packed_us_int` + `0x01010101u` zero-point bias) runs `3.106x` faster (`0.539` vs `1.675 ms`, `13.93` vs `4.49 TOPS`, `0/114,688` mismatches) than naive sign-extended `char4` nibble unpacking.
model-scope: any OpenCL INT8/INT4 GEMV, small-M MoE/decode projection, or quantized KV-cache attention kernel on Intel Arc GPUs
preconditions: OpenCL kernel targets `cl_khr_integer_dot_product` (`__opencl_c_integer_dot_product_input_4x8bit_packed`) for INT8 or INT4-in-DP4a inner loops
failure-modes: 3.1x slowdown from naive per-nibble `(char)((int)((w>>s)&15)-8)` sign-extension before `dp4a`; `12.85-13.98x` compute loss from keeping large-`M` GEMMs (`M >= 64..1024`) on `dp4a` (`3.88 TOPS`) instead of OpenCL XMX `dpas`/`dpasw` (`49.8-54.2 TOPS`); fake `42-153 TOPS` microbenchmark artifacts when loop operands are loop-invariant and hoisted by IGC
---

## Hardware & Mathematical Mechanism

Measured on live **Intel Arc A750 (`acm-g10`, `28` Xe-cores, OpenCL 3.0 NEO / IGC `26.44`, `SIMD16`, `128-GRF`, `0 B` spill, clock-warmed anti-LICM loops, `DMESG_DELTA=0`)**:

| OpenCL `dp4a` Variant (`N=114,688`, `iters=512`) | ISA `dp4a` (`sat`) | Median Time | Measured TOPS | Key Lowering Behavior |
|---|---|---|---|---|
| `dot_acc_sat(char4, char4, int)` (XOR anti-LICM) | `160` (`160` sat) | `0.561 ms` | `26.80 TOPS` | Identical ISA (`359` lines) to packed form |
| `dot_acc_sat_4x8packed_ss_int(u, u, int)` (XOR) | `160` (`160` sat) | `0.561 ms` | `26.79 TOPS` | Emits `dp4a (16\|M0) (sat)r2, ...` |
| `acc += dot_4x8packed_ss_int(u, u)` (XOR) | `160` (`0` sat) | `0.561 ms` | `26.79 TOPS` | 100% fused into unsat `dp4a` (no separate `add`) |
| Manual `char4` `(int)a.x*b.x + ...` (XOR) | `160` (`0` sat) | `0.561 ms` | `26.79 TOPS` | IGC auto-vectorizes to native `dp4a` |
| Pure `dp4a` ceiling (`1-acc` vs `4-acc` sat vs unsat) | `160` (`160`/`0`) | `0.398` / `0.412` / `0.412 ms` | **`37.79`** / `36.50` / `36.50 TOPS` | `(sat)` modifier adds **`0.0%` cycles** |
| INT4-in-DP4a naive nibble `(int)(w&15)-8` + `ss` | `16` (`0` sat) | `1.675 ms` | `4.49 TOPS` | Shift/mask/subtract/pack dominates ALU |
| **INT4-in-DP4a SWAR `u4xs8` (`0x0F0F0F0Fu` + bias)** | `82` (`0` sat) | **`0.539 ms`** | **`13.93 TOPS` (`3.106x`)** | **`0/114,688` mismatches (bit-exact)** |

1. **Zero-Cost `(sat)` and Full `+=` Fusion in OpenCL 3.0:** Unlike older drivers where `dot_acc_sat` risked extra clamp ops or `acc += dot_4x8packed_*` emitted separate `dp4a(..., 0)` + `add`, IGC `26.44` lowers `dot_acc_sat*` directly to single-instruction `dp4a (16|M0) (sat)dst, acc, a, b` at **zero cycle penalty** (`0.412 ms` vs `0.412 ms` unsat), and fuses `acc += dot_4x8packed_ss_int(a, b)` into single-instruction non-saturating `dp4a`. Even manual 4-way `char4` dot products auto-vectorize to identical `dp4a` ISA when all 4 lanes come from the same packed 32-bit `char4` word.
2. **SWAR `u4xs8` Eliminates Per-Nibble Sign Extension (`3.106x` Win, Bit-Exact):** Unpacking 8 signed 4-bit weights (`q - 8`) into two `char4` vectors requires 8 shifts, 8 masks, 8 subtractions, and 8 byte inserts (`4.49 TOPS`). Instead, keep weights as unsigned `0..15` nibbles in two SWAR masked words (`lo = w & 0x0F0F0F0Fu`, `hi = (w >> 4) & 0x0F0F0F0Fu`), accumulate with mixed-sign `dot_4x8packed_us_int(lo, x_even)` and `dot_4x8packed_us_int(hi, x_odd)`, and subtract the zero-point bias once using `xsum = dot_4x8packed_us_int(0x01010101u, x)` (`13.93 TOPS`, **`3.106x` faster**, `0/114,688` mismatches).
3. **Anti-LICM Benchmarking Hazard:** On non-saturating `acc += dot_4x8packed_ss_int(a0, b0)` with loop-invariant `a0, b0`, IGC strength-reduces or hoists the dot product out of the loop, fabricating fake `42.5–153.3 TOPS` microbenchmark readings. Always feed loop-dependent data or accumulator feedback (`a0 ^= (uint)c0`) and check `dp4a` instruction count in `ocloc disasm`.
4. **When to Leave `dp4a` for OpenCL XMX:** On a real INT8 GEMM (`M=1024, N=4096, K=2048`), OpenCL `dp4a` (`vload4`, `16x16` WG, `SIMD16`) achieves `3.88 TOPS` (`4.430 ms`), whereas 0-spill OpenCL `dpasw.8x8` achieves `54.20 TOPS` (`0.317 ms`, **`13.98x` faster**, bit-exact). Keep `dp4a` strictly for `M < 24` GEMV/decode and non-transposed `int8` KV attention (`M <= 32`).

## Actionable Rule

1. Use `acc += dot_4x8packed_ss_int(a, b)` (or `dot_acc_sat_4x8packed_ss_int` when clamping is desired — `0%` overhead) on `uint`/`uint4` loads; never unpack `uint` into scalar `char4` elements solely to call `dot_acc_sat`.
2. For 4-bit quantized weights on `dp4a` paths (e.g. `M=1..16` decode GEMV), replace per-nibble sign-extension with SWAR `lo = w & 0x0F0F0F0Fu; hi = (w >> 4) & 0x0F0F0F0Fu` + `dot_4x8packed_us_int` + `dot_4x8packed_us_int(0x01010101u, x)` zero-point bias (`3.1x` speedup, bit-exact).
3. Route `M >= 24..64` INT8/INT4 GEMMs off `dp4a` onto OpenCL XMX (`intel_sub_group_i8_i8_split_matrix_mad_k32` / `i4_i4_matrix_mad_k64`); audit with `gpu_diag.py xe-audit` (`AUDIT_XE_DP4A_TRAP`) and `xe-hotspots` (`XE_XMX_ZERO_IN_GEMM`).

## Verification & Falsifier

- Run `ocloc disasm` and verify `dp4a` count matches loop unroll factor (`0` `mul+add` scalar fallback, `0` LICM hoisting) and `spill_size == 0`.
- Verify bit-exact parity (`0` mismatches) between SWAR `u4xs8` + bias and reference signed nibble unpacking across randomized inputs.
- **Falsifier:** On memory-bandwidth-bound `M=1` GEMV (`K >= 4096`) where GDDR6 `424 GB/s` is already saturated at `~340–380 GB/s`, SWAR `u4xs8` reduces ALU/register pressure (`128-GRF`) even if wall-time speedup is bounded by DRAM bandwidth rather than `3.1x`.

## Pitfalls

- Benchmarking `acc += dot_4x8packed_ss_int(a0, b0)` without loop-variant inputs lets IGC hoist the dot product out of the loop (`153 TOPS` illusion).
- Running `dp4a` on prefill GEMM (`M >= 64`) wastes `12-14x` compute throughput compared to pure OpenCL `dpasw.8x8`.

## Related Recipes

- [xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16](xe1-opencl-xmx-dpas-dpasw-a-type-trap-block-io-and-xe2-simd16.md)
- [xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps](xe1-pipe-cycle-budget-xmx-int8-int4-and-xve-traps.md)
- [xe1-subgroup-collectives-swar-bfn-and-magic-bias-i8-pack](xe1-subgroup-collectives-swar-bfn-and-magic-bias-i8-pack.md)
- [procedural-bytesum-codebook-fused-dp4a-and-dual-limb-int8](../gemm-quant/procedural-bytesum-codebook-fused-dp4a-and-dual-limb-int8.md)
