# `smem-lut-variable-bitstream-and-bmma-pq-ge8-anti`

- **Op:** `gemm.projection`
- **Bottleneck:** `compute-bound`
- **Backend:** `cuda`
- **Verdict:** `ANTI`
- **Source:** `kb`
- **Hook:** Porting CPU LUT kernels (243-entry 5-trit SMEM tables), variable-rate compacted-sign bitstreams compacted bitstreams, or `p*q >= 8` bit-serial `BMMA` onto `sm_89` GPUs regresses `1.6x..25x` vs `IMMA.16832.S8` + `PRMT`/`LOP3` due to LSU saturation, random bank conflicts, and `BMMA` quadratic pass scaling.

## Mechanism & Math
1. **CPU LUT Ratio Fails on GPUs:** The LUT advantage ratio $A = \frac{g W r_L}{D r_D}$ wins on edge CPUs (`D = 16` `SDOT`, `g*W = 40` products/L1-load). On `sm_89`, `IMMA.16832.S8` executes $D = 128$ MACs/thread/inst (`512 ops/clk/subcore`), whereas SMEM `LDS` shares the `0.5 warp-inst/clk/SM` LSU pipe (`0.125/subcore`). Even an impossible 0-conflict `LDS.128` LUT achieves only `0.625x` of `IMMA.S8`, and realistic 4..16-way random conflicts collapse it to `0.156x..0.039x` (`0.625x..0.156x` of `dp4a`).
2. **Variable-Rate Bitmap/Compacted Signs (variable-rate compacted-sign bitstreams) Break SIMT Coalescing:** Tracking running `popc` offsets into a compacted sign stream per 32 weights forces unaligned 64-bit dynamic shifts, data-dependent warp execution paths, and variable-stride row offsets incompatible with static CUDA Graph buffer shapes and `LDG.128` Tensor Core tile loaders.
3. **Bit-Serial `BMMA` Quadratic Penalty (`p * q >= 8`):** `BMMA.168256` delivers `8x` the bit-ops of `IMMA.16832.S8` (`1.40 POPS` vs `176.5 TOPS`), so $p$-bit weights $\times$ $q$-bit activations require $p \cdot q / 8$ of `IMMA.S8`'s time *before* counting bit-plane transpose overhead. At `W1A8` (`p*q=8`) it ties/loses (`+pack` overhead); at `W1.58xA8` or `W4A4` (`p*q=16`) it is **`2.00x` slower** in raw MMA cycles alone.

## Actionable Rule
1. **Ban** SMEM LUTs for 2/3/4/5-trit inner loops on `sm_80+` whenever register `PRMT` (`<=16` entries) or `* 3` base-3 unpack + `IMMA.S8` / `dp4a` applies.
2. **Ban** `BMMA` whenever $p \cdot q \ge 8$; restrict `BMMA.168256` strictly to $p \cdot q < 8$ (`W1A1` KV coarse prefilter, `2-plane` vocab prune, opt-in `W1A4`).

## Verification & Falsifier
- **Empirical probe:** 243-entry SMEM LUT yields `0.156x..0.039x` of `IMMA.S8` at 4..16-way conflicts; `BMMA` is `2.00x` slower at $p \cdot q = 16$ (`W1.58xA8`, `W4A4`).
- **Empirical probe:** 256-entry SMEM LUT adds `BAR.SYNC + STS + 4x LDS.32` vs `0` SMEM/barriers for `* 3` + `PRMT` + `dp4a`.
- **Falsifier:** On `sm_61` without `IMMA` and with `> 64`-entry arbitrary non-linear codebooks (`IQ2`/`IQ3`), a preloaded `int32_t lut[256]` in SMEM can still win if `mio_throttle <= 8%`.

## Pitfalls
- Benchmarking `BMMA` without billing the online activation bit-plane transpose (`X -> b1` planes) overstates `BMMA` speedups.
