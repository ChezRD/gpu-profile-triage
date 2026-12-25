---
id: mio-throttle-split-cp-async-and-ldsm-x4
op: cuda.kernel
technique: mio-queue-pressure-reduction
bottleneck: mio-throttle
hardware: NVIDIA sm_80..sm_120 (Ampere through Blackwell)
regime: SMEM-staged GEMM / quantized matmul kernels exhibiting `smsp__warp_issue_stalled_mio_throttle_per_warp_active` > 8%
verdict: WIN
effect: Splitting `cp.async` bursts across K-sub-tiles, hoisting preloads, widening `ldmatrix` to `LDSM.x4`, and moving LUTs out of divergent `__constant__` memory into warp registers (<=16 B) or SMEM (256 entries) drives MIO stall percentage to <=8% and eliminates serialized `LDC` bank stalls.
model-scope: any quantized or dense GEMM / attention kernel using SMEM staging and dequantization LUTs
preconditions: `ncu` reports `mio_throttle > 8%`; kernel issues large unsplit `cp.async` bursts, narrow `LDSM.x2`, or warp-divergent `__constant__` LUT reads (>=32 entries)
failure-modes: saturating the MIO/LSU instruction queue with back-to-back memory ops; serializing warp execution on divergent constant-cache (`LDC`) accesses; increasing register pressure above occupancy cliff when hoisting too many preloads
---

## Hardware & Mathematical Mechanism

On NVIDIA SMs (`sm_80+`), `cp.async`, shared-memory loads/stores (`LDS`/`STS`/`LDSM`), special function units, and constant-cache loads (`LDC`) share the Memory Input/Output (MIO) pipeline and its finite instruction queue. Three anti-patterns saturate this queue (`mio_throttle > 8%`):

1. **Unsplit `cp.async` bursts:** Issuing all global-to-shared async copies for a full K-tile back-to-back floods the MIO/LSU queue at a single point in the loop, stalling subsequent `LDSM` and MMA issue.
2. **Narrow `LDSM.x2` vs `LDSM.x4`:** `LDSM.x4` loads four $8 \times 8$ matrices in a single MIO instruction, cutting `ldmatrix` MIO queue occupancy in half compared to `LDSM.x2` for the same fragment bytes.
3. **Divergent `__constant__` LUTs ($\ge 32$ entries):** The constant cache (`LDC`) is broadcast-optimized; when threads in a warp index different entries of a $\ge 32$-entry LUT in `__constant__` memory, the hardware replays the instruction serially (up to 32-way serialization).

## Actionable Rule

1. Interleave and split `cp.async` global-to-shared transfers across K-sub-tiles rather than issuing an entire stage burst at once, and hoist initial tile preloads ahead of the main MMA loop.
2. Prefer `LDSM.x4` (`ldmatrix.sync.aligned.m8n8.x4`) over `.x2` wherever fragment geometry allows, halving MIO issue slots per loaded MMA operand tile.
3. Relocate dequantization lookup tables by size:
   - $\le 16\text{ B}$ LUTs: keep in warp registers and index via `__shfl_sync` or `__byte_perm` (zero MIO traffic).
   - 256-entry LUTs: preload once before the K-loop into `__shared__ int32_t[256]` (uniform latency, avoids `LDC` replay).
   - Never place warp-divergent $\ge 32$-entry LUTs in `__constant__` memory.

## Verification & Falsifier

- Run `ncu` and inspect `smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct`: require `<= 8%` after transformation.
- Disassemble the compiled cubin with `nvdisasm`: verify `LDSM.16.M88.4` (`LDSM.x4`) instructions in the inner K-loop and zero divergent `LDC` instructions on LUT indices.
- Falsifier: if `mio_throttle` drops but total kernel runtime regresses, check `cuobjdump --resource-usage` for register-count increases that dropped active warps/SM below the latency-hiding threshold.

## Pitfalls

- Hoisting too many fragment preloads increases live register count and can trigger local-memory spills (`STL`/`LDL`) or drop occupancy from 2 CTAs/SM to 1 CTA/SM.
- Placing a 256-entry LUT in SMEM with 1-byte or 2-byte stride instead of 4-byte (`int32_t[256]`) can introduce extra bank conflicts or byte-unpack overhead; benchmark `int32_t` spacing against SMEM capacity.
- Leaving `cp.async.commit_group` / `cp.async.wait_group` overly coarse prevents the compiler and hardware from overlapping sub-tile transfers with MMA math.
