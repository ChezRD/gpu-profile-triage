# `sm89-atomic-f32-global-ftz-vs-shared-nonftz-and-sys-scope-downgrade`

- **Op:** `cuda.kernel`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** On `sm_89` (`CUDA 13.5`), `atomicAdd(float*, float)` has opposite subnormal semantics by address space — global lowers to hardware-FTZ `ATOMG`/`RED.E.ADD.F32.FTZ` (`0x00400000 + 0x00400000 -> 0`) while shared lowers to non-FTZ `ATOMS.CAST.SPIN` (`-> 0x00800000`), `atom.global.add.f64` preserves `sNaN` without quieting, `bf16x2` atomics emulate via `HFMA2 + CAS`, and `ptxas 13.5` silently downgrades `atom.shared.sys.add.u32` to plain `ATOMS.ADD`.

## Mechanism & Silicon Evidence (`sm_89`, `CUDA 13.5`)
1. **Global vs. Shared `atomicAdd(float*, float)` FTZ Split:**
   - **Global memory (`sm_89`):** emits `ATOMG.E.ADD.F32.FTZ.RN.STRONG.{SM,GPU,SYS}` (or `RED.E.ADD.F32.FTZ.RN.STRONG.*` when return value is unused) across all three scopes (`.cta`, `.gpu`, `.sys`). Subnormals are flushed to zero on input and output:
     - `0x00000001 + 0x00000001 -> 0x00000000`
     - `0x00400000 + 0x00400000 -> 0x00000000` (flushed instead of `2^-126`)
     - `0x007FFFFF + 0x00000001 -> 0x00000000`
     - `0x80000001 + 0x00000000 -> 0x00000000` (`+0`, not `-0`)
   - **Shared memory (`sm_89`):** emits `ATOMS.CAST.SPIN` (software CAS loop with IEEE non-FTZ `FADD`), preserving subnormals bit-for-bit:
     - `0x00400000 + 0x00400000 -> 0x00800000`
     - `0x80000001 + 0x00000000 -> 0x80000001`
   - Requesting non-FTZ FP32 atomics (`atom.global.add.noftz.f32`, `atom.shared.add.noftz.f32`) or native `atom.add.bf16x2.global` is **rejected by `ptxas 13.5` on `sm_89`** (`requires .target sm_90 or higher`).
2. **`half2`, `bf162`, and `double` Atomic Lowering (`sm_89`):**
   - **`half2`:** global uses native `ATOM.E.ADD.F16x2.RN.STRONG.GPU` (non-FTZ); shared uses `HADD2` + `ATOMS.CAST.SPIN` (non-FTZ) — global and shared match bitwise across subnormals, signed zeros, and NaNs.
   - **`bf162`:** `<cuda_bf16.hpp>` emulates `atomicAdd(__nv_bfloat162*, ...)` via `HFMA2.BF16_V2` + `ATOMG.E.CAS.STRONG.GPU` (global) and `HFMA2.BF16_V2` + `ATOMS.CAS` (shared) — non-FTZ, but suffers CAS retry amplification under contention.
   - **`double` (`atom.global.add.f64`):** non-FTZ (`0x0000000000000001 + 1 -> 0x0000000000000002`), and **does NOT quiet signaling NaNs** (`1.0 + 0x7FF0000000000001 -> 0x7FF0000000000001`, bit 51 stays `0`).
3. **Silent `atom.shared.sys` Scope Downgrade:**
   - `ptxas 13.5` silently accepts `atom.shared.sys.add.u32` and lowers it to plain `ATOMS.ADD`, discarding the `.sys` scope (shared memory is CTA-local and cannot synchronize with host/peer GPUs).

## Actionable Rule
1. **Never assume global and shared `atomicAdd(float*, float)` agree on tiny/subnormal gradients (`< 2^-126`) on `sm_89`:** if subnormal preservation matters (e.g., tiny loss/gradient sums before scaling), accumulate in shared/register non-FTZ or scale values out of the subnormal range before global atomic reduction (or target `sm_90+` `.noftz`).
2. **Avoid contended global `atomicAdd(__nv_bfloat162*, ...)` on `sm_89`:** it compiles to a global `CAS` loop (`HFMA2 + ATOMG.CAS`); aggregate per warp/CTA in FP32 first, or use deterministic 2-stage reduction (`0 ATOM/RED`).
3. **Ban `atom.shared.sys.*` in inline PTX:** shared memory is CTA-scoped; use `.cta` on shared atomics and `.global.sys` (with explicit acquire/release fences) for host/peer visibility.
4. **Canonicalize/screen `sNaN` inputs before `atom.global.add.f64`** if downstream CPU/GPU code assumes quiet NaNs.

## Verification & Falsifier
- Run `gpu_diag.py hygiene <src> --strict` (`SYNC-13_ATOM_SHARED_SYS_DOWNGRADE`) and inspect SASS via `gpu_diag.py sass-inspect <bin> --grep "ATOM|RED"`.
- Falsifier: reducing `2^-127 + 2^-127` (`0x00400000`) through global `atomicAdd` returns `0.0f` (`ATOMG.E.ADD.F32.FTZ`) while the identical reduction through `__shared__` returns `2^-126` (`0x00800000`).

## Related Recipes
- [ftz-subnormal-div-sqrt-speedup-vs-underflow-trap](../epilogue-norm-math/ftz-subnormal-div-sqrt-speedup-vs-underflow-trap.md)
- [ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync](ptx-memory-model-scopes-atomic-ref-mbarrier-and-cluster-sync.md)
- [l2-discard-cctl-rml2-fire-and-forget-red-prefetch-and-evict-hints](l2-discard-cctl-rml2-fire-and-forget-red-prefetch-and-evict-hints.md)
