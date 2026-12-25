# `cody-waite-fma-exp2-offload-zero-f2i`

- **Op:** `attention.prefill`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Splitting SFU-saturated softmax exp2 50/50 across MUFU.EX2 and magic-bias zero-F2I Cody-Waite Horner-3 FMA emulation boosts throughput +46.3% on sm_89 (1338.9 -> 1958.8 Gexp2/s at 1.72e-5 softmax rel-L2), whereas naive floorf/__float2int_rz F2I emulation regresses -45.8% by hitting VQ_MUFU.

## Mechanism & Math
On consumer and datacenter GPUs alike, special-function (`MUFU.EX2`) throughput scales much more slowly than FMA throughput (e.g., `16 SFU/SM` vs `128 FP32/SM` = `1:8` on `sm_89`). When attention prefill or large-tile softmax saturates the `MUFU` pipe, a fraction of elements can be offloaded to the idle FMA pipe via Cody-Waite range reduction $x = k + f$ ($k = \lfloor x \rfloor, f \in [0, 1)$) and a degree-3 minimax Horner polynomial $p(f) = 1.0 + f(c_1 + f(c_2 + f c_3))$, recombining $2^k \cdot p(f)$ by adding `k << 23` directly into the IEEE-754 exponent bits of $p(f)$. **Critical SASS constraint:** using `floorf(x)` + `__float2int_rz(k)` emits `F2I.FTZ.FLOOR`, which routes through the **exact same 2-credit `VQ_MUFU` queue as `MUFU.EX2`**, cutting throughput almost in half! Instead, computing $x_r = \text{fadd\_rd}(\max(x, -126.0f), 1.5 \cdot 2^{23})$ (`0x4B400000`) emits `FADD.RM` + `FADD`, extracting `k` from the low mantissa bits of `xr` (`__float_as_uint(xr) << 23`) with **zero `F2I` instructions**.

## Actionable Rule
1. Profile with NCU first: apply FMA `exp2` offloading **only** when `MUFU` / `sfu_or_epilogue_bound` is a top stall/limiter and `FMA` pipe utilization has headroom.
2. Implement range reduction strictly via round-to-minus-infinity magic bias (`__fadd_rd(xc, 12582912.0f)` -> `FADD.RM`), **never** `floorf` / `rintf` / `__float2int_*` (inspect `cuobjdump -sass` to confirm **0 `F2I`** in the emulated path).
3. Balance the split ratio to match the GPU's `FP32 : SFU` ratio (`~50% MUFU / 50% FMA` on `sm_89`'s `8:1` ratio; `25% MUFU / 75% FMA` when SFU is `16:1` or deeper) — never offload 100% to FMA unless SFU is completely blocked.

## Verification & Falsifier
- **Silicon probe (`sm_89 @ 2535 MHz`):**
 - `100% MUFU.EX2`: `0.200 ms` (`1,338.94 Gexp2/s`, `20 regs`).
 - `25% MUFU / 75% FMA (with F2I)`: `0.370 ms` (`725.11 Gexp2/s`, **-45.8% regression**).
 - `25% MUFU / 75% FMA (zero-F2I magic bias)`: `0.186 ms` (`1,439.68 Gexp2/s`, `+7.5%`).
 - `50% MUFU / 50% FMA (zero-F2I magic bias)`: **`0.137 ms` (`1,958.77 Gexp2/s`, +46.3%, `18 regs`)**.
 - `100% FMA (zero-F2I)`: `0.276 ms` (`973.77 Gexp2/s`, `-27.3%`).
- **FP64 parity:** Max rel error on `[-20, 0]` = `8.77e-5`; 50/50 softmax rel-L2 = `1.72e-5`.
- **Falsifier:** If `cuobjdump -sass` shows `F2I` in the inner loop, or if `FMA` pipe utilization is already `> 75%`, offloading `exp2` to FMA regresses latency.

## Pitfalls
- Forgetting to clamp `x >= -126.0f` before adding `(ki << 23)` wraps the 8-bit IEEE-754 exponent into positive/NaN values on large negative attention masks (`-inf` / `-1e9`).
- Using `1.5 * 2^23` with round-to-nearest (`+`) instead of round-down (`__fadd_rd`) yields `f in [-0.5, 0.5]`; coefficients must match the chosen reduction interval (`[0, 1)` for `rd` vs `[-0.5, 0.5]` for `rn`).
