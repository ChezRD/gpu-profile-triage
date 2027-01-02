# `sm100-credux-f32-and-cross-arch-opcode-recycling`

- **Op:** `cuda.kernel`
- **Bottleneck:** `kernel-selection`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `core`
- **Hook:** `redux.sync.{min,max}.f32` compiles to single-instruction `CREDUX.MAX.F32 URd, Rs` (`0x2cc`) strictly on datacenter Blackwell (`sm_100a`) and is **rejected by `ptxas` on consumer `sm_120a`**, while raw SASS hex opcodes (`0x236`, `0x235`, `0x3d2`), `c[0]` addressing (`ULDC` vs `LDCU`), and `.reuse` encodings change meaning across SM generations (hard `ANTI` against unguarded cross-arch binary patching).

## Mechanism & Math
Two complementary low-level Blackwell/Ampere ISA facts govern warp reductions and binary SASS tooling:
1. **`sm_100a` Hardware FP32 Warp Reduction (`CREDUX`, opcode `0x2cc`):**
   - PTX 8.6 `redux.sync.{min,max}.f32` (with optional `.abs` / `.NaN`) compiles on `sm_100a` to a single **`CREDUX.MAX.F32 UR6, R11`** (`0x000000000b0672cc`), collapsing a 5-stage `SHFL.BFLY` + `FMNMX` butterfly tree (10 instructions + 5× LSU/MIO hops) into 1 instruction that writes directly into a Uniform Register (`URd`).
   - **Critical `sm_100a` vs `sm_120a` split:** Consumer Blackwell **`sm_120a` does NOT implement `redux.f32`** — `ptxas 13.5` hard-fails compilation with `Instruction 'redux.f32' not supported on .target 'sm_120a'`. On `sm_80..sm_89` and `sm_120a`, keep the sign-bit/non-negative integer `REDUX.MAX` (`__reduce_max_sync` on `__float_as_uint(fabsf(x))`) or 5-stage `SHFL.BFLY` + `FMNMX` path.
2. **Ampere+ GF(2) Carry-Less Multiply-Add (`CLMAD`):**
   - Starting on `sm_80+`, hardware `CLMAD` executes carry-less polynomial multiply-XOR directly on the integer pipe, accelerating CRC/GCM/GF(2) hashing and binary linear codes without bit-serial loops.
3. **Hard `ANTI` — Cross-Architecture Hex Opcode Recycling & Encoding Drift:**
   - NVIDIA aggressively **recycles raw 12-bit SASS opcode IDs across SM generations**: e.g., `0x236` (`HMMA.884` on Volta -> `VIADD` on later SMs), `0x235` (`HFMA2.MMA` -> `IADD`), `0x3d2` (`TTULD` -> `TTUCLOSE`).
   - Constant-bank `c[0x0]` instruction encodings and descriptor formats also shift across rungs: `sm_75..sm_89` emit `ULDC.64 UR4, c[0x0][0x118]` (DWORD-indexed immediate `0x46 * 4 = 0x118`), whereas `sm_90a..sm_120a` migrate to `LDC`/`LDCU.64` + `desc[UR4]` tensor/global descriptors (`LDCU.64 UR4, c[0x0][0x358]`), and legal `.reuse` bitmask combinations shrink from 7 on `sm_75` to 4 on `sm_90`.
   - Any cubin binary patcher (like `LDSM` `0x83b` or `batch_t` control-code injection) MUST gate on the exact ELF `EF_CUDA_SM` (`sm_XX`) AND verify decoded mnemonics via `nvdisasm` rather than matching raw hex masks across architectures.

## Actionable Rule
1. **Gate `redux.sync.{min,max}.f32` (`CREDUX`) strictly to `r4_bw_dc` (`sm_100a`) rung files** (never guard only with `__CUDA_ARCH__ >= 1000`, which breaks `sm_120a`!). For `sm_80..sm_90a` and `sm_120a`, use `__reduce_max_sync` (`REDUX.MAX`) on non-negative FP32 bit patterns (`fabsf` / order-preserving float-to-sortable-int flip) for single-instruction warp max/min!
2. **Never apply hardcoded SASS hex patches across SM generations:** Assert exact `EF_CUDA_SM` + pre-patch mnemonic verification via `nvdisasm --emit-json` before mutating any cubin word, and verify with a live startup self-test.

## Verification & Falsifier
- **Local CUDA 13.5 (`nvcc` + `nvdisasm -c -hex`) proof:**
  - `sm_100a`: `asm("redux.sync.max.f32 %0, %1, 0xffffffff;")` compiled cleanly to `CREDUX.MAX.F32 UR6, R11 ; /* 0x000000000b0672cc */`.
  - `sm_120a`: identical PTX failed at assembly with `ptxas error: Instruction 'redux.f32' not supported on .target 'sm_120a'`.
  - `c[0x0]` encoding verified: `sm_89` emitted `ULDC.64 UR4, c[0x0][0x118]` (`0x0000460000047ab9`, DWORD `0x46 * 4 = 0x118`) vs `sm_100a`/`sm_120a` `LDCU.64 UR4, c[0x0][0x358]` (`0x00006b00ff0477ac`) + `LDG.E.CONSTANT ..., desc[UR4][R10.64]`.
- **Falsifier:** Run `gpu_diag.py ptxas-matrix <file.cu> --archs sm_80,sm_86,sm_89,sm_90a,sm_100a,sm_120a` whenever adding PTX `asm` blocks; any `sm_100a`-only instruction unguarded against `sm_120a` fails immediately at compile time.

## Pitfalls
- Guarding `sm_100a`-only PTX (`redux.sync.max.f32`, `tcgen05` `UTC*`) with `#if __CUDA_ARCH__ >= 1000` silently breaks `sm_120a` (`__CUDA_ARCH__ == 1200 >= 1000`!). Always isolate architecture-specific ISA inside per-rung `MmaTile` traits (`r4_bw_dc` vs `r5_bw_rtx`, `BAN-14`).
- Using raw `0x236` / `0x235` / `0x3d2` hex signatures in custom binary scanners misclassifies instructions across Volta/Turing/Ampere/Ada/Hopper/Blackwell.
