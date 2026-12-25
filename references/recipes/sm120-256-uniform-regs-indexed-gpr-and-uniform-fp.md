# `sm120-256-uniform-regs-indexed-gpr-and-uniform-fp`

- **Op:** `cuda.kernel`
- **Bottleneck:** `register-pressure`
- **Backend:** `cuda`
- **Verdict:** `WIN`
- **Source:** `core`
- **Hook:** Consumer Blackwell (`sm_120a`) expands the Uniform Register file (`64 -> 256` `UR`), adds native Uniform FP32 (`UFFMA`/`UFADD`/`UFMUL`/`UF2FP`, emitted by `nvcc 13.5` on `sm_120a` but NOT on `sm_100a`), and supports uniform-indexed GPRs (`R[URx]`) eliminating stack spills from runtime-indexed register arrays — with a strict `gap >= 2` no-forwarding hazard rule from UDP to SIMT ALU.

## Mechanism & Math
On Turing through Ada (`sm_75..sm_89`), the Uniform Datapath (UDP) provides only `64` 32-bit uniform registers (`UR0..UR63`), supports integer/address operations (`UIMAD`, `UIADD3`, `ULOP3`, `USHF`, `ULDC`), and forces runtime-indexed local register arrays (`float arr[16]; arr[uniform_idx]`) into local memory stack spills (`STL.128` / `LDL`, `BAN-09`). Consumer Blackwell (`sm_120a` / RTX 50-series) upgrades UDP substantially:
1. **4x Uniform Register Capacity (`UR0..UR255`):** Holds far more warp-invariant base pointers, tile strides, scale factors, and loop invariants without spilling into per-thread `R0..R255` GPRs (freeing per-thread register file capacity for higher CTA occupancy).
2. **Native Uniform FP32 (`UFFMA` `0x255`, `UFADD`, `UFMUL`, `UF2FP`, `UMOV64IUR`, `UCS2UR`):** Executes warp-uniform FP32 scalar math (per-tile scales, reciprocal norms, RoPE base frequencies, dequant multipliers) directly on UDP at **0 SIMT FP32/INT pipe cycles**, then broadcasts `URx` straight into SIMT instructions (`FADD R4, R0, UR4`). Crucially, `nvcc 13.5` emits `UFFMA` on **`sm_120a`**, whereas **`sm_100a` (datacenter Blackwell) does NOT emit `UFFMA`** on the identical source!
3. **Uniform-Indexed GPRs (`R[URx]`):** Allows indexing a contiguous register slice dynamically by a uniform register `URx` at 0 extra issue-cycle penalty (avoiding `STL`/`LDL` stack frames and giant `SEL` trees on `sm_120a`; note `HMMA` requires `URd == URc` alignment constraints).
4. **UDP -> SIMT ALU No-Forwarding Hazard:** The uniform datapath does NOT forward newly written `URx` values into the SIMT ALU in 1 cycle. In hand-written/patched SASS (and when auditing stall counts), enforce a minimum **`gap >= 2` cycles** between a UDP producer (`UIADD3`/`UFFMA`/`LDCU`) and a SIMT consumer reading `URx` or `R[URx]` — violating it causes silent stale-register reads.

## Actionable Rule
1. **Maximize warp-uniformity in CUDA C++ for `sm_80..sm_120a`:** Derive loop bounds, K-tile pointers, per-tile FP32 scales, and dynamic table indices strictly from warp-invariant expressions (or `__shfl_sync(0xFFFFFFFFu, val, 0)`), so `ptxas` hoists them into `UR` (`UIADD3`/`UIMAD` on `sm_75+`, and `UFFMA`/`UFADD` on `sm_120a`) instead of burning per-thread GPRs and SIMT cycles.
2. **Never assume `sm_100a` and `sm_120a` share identical UDP/FP ISA:** Keep `sm_100a` (`r4_bw_dc`) and `sm_120a` (`r5_bw_rtx`) in separate compilation rungs; verify `UFFMA` / `LDCU` / `0 STL/LDL` independently via `gpu_diag.py ptxas-matrix --archs sm_89,sm_100a,sm_120a`.
3. **Keep compile-time unrolling on `sm_75..sm_89`:** Do NOT rely on runtime-indexed `arr[u]` avoiding `STL`/`LDL` on `sm_75..sm_89` (still spills `STL.128`/`LDL` on Ada/Ampere!); use compile-time `CpAsyncRange`/template unrolling for cross-rung code (`BAN-09`), and reserve uniform-indexed register tables strictly for `sm_120a`-specific paths.

## Verification & Falsifier
- **Local CUDA 13.5 (`nvcc` + `nvdisasm -c -hex`) cross-arch proof on identical source (`k_test_ur_fp_credux` & `k_rur_ufp`):**
  - `sm_120a`: emitted `LDCU.64 UR6/UR8`, `5x UFFMA UR4, UR4, UR6, UR7` (`0x255`), `FADD R4, R0, UR4`, and **`0` `STL`/`LDL`** on `arr[ui]`.
  - `sm_100a`: emitted `LDCU.64 UR4`, **`0` `UFFMA`** (fell back to SIMT FP32), **`0` `STL`/`LDL`**.
  - `sm_75` / `sm_80` / `sm_89`: emitted `ULDC.64 UR4`, `0` `UFFMA`, and **`6` `STL.128`/`LDL` spills** on `arr[ui]`.
- **Falsifier:** Inspect `nvdisasm` for `UR` / `UFFMA` / `LDCU` vs `R` / `STL` / `LDL`; if a warp-invariant scale still compiles to `FFMA R*` on `sm_120a`, a thread-dependent value leaked into the expression (break it with `__shfl_sync(..., 0)` or hoist out of `threadIdx`-dependent branches).

## Pitfalls
- Writing `arr[threadIdx.x & 7]` instead of a warp-uniform index disables uniform register indexing everywhere and triggers `STL`/`LDL` stack frames on all architectures.
- Hand-patching `UR` producer stall counts down to `1` before a SIMT `R[URx]` or `FADD R, R, UR` consumer triggers silent wrong answers due to missing UDP->ALU bypass forwarding.
