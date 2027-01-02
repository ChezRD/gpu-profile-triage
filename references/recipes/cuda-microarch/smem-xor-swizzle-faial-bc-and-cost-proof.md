---
id: smem-xor-swizzle-faial-bc-and-cost-proof
op: cuda.kernel
technique: smem-xor-swizzle-and-static-bank-proof
bottleneck: smem-bank-conflict
hardware: NVIDIA CUDA GPUs (32-bank 4-byte-stride shared memory, sm_61..sm_120)
regime: 2D SMEM-tiled GEMM, transpose, or attention kernels with column/strided warp reads or `ldmatrix` loads
verdict: WIN
effect: Applying XOR swizzle (`col ^ (row & mask)`) or +4 B row padding eliminates 2-way to 32-way SMEM bank conflicts, statically provable to `bank_conflict_bound == 0` in <2 s via Z3 layout synthesis and `faial-bc`/`faial-cost`.
model-scope: any GPU kernel staging 2D tiles in shared memory
preconditions: 2D SMEM tile row stride is a multiple of 128 B (32 banks x 4 B) causing multi-way bank conflicts during transposed reads, `ldmatrix`, or vectorized stores; global loads/stores also require coalescing verification
failure-modes: unswizzled power-of-two SMEM row strides causing 2-way to 32-way bank serialization (`shared_ld_bc > 10k`); padding that wastes SMEM capacity and breaks 128-bit (`cp.async` / `LDG.128`) alignment
---

## Hardware & Mathematical Mechanism

GPU shared memory is organized into 32 banks of 4-byte width (`bank(addr) = (addr / 4) mod 32`). Whenever a 2D tile has row stride $S \equiv 0 \pmod{128\text{ B}}$ (e.g., 64 FP16 elements or 128 INT8/FP8 elements per row), elements in the same column across rows map to the exact same bank. A warp reading down a column or issuing strided `LDSM` / `LDS.128` loads suffers up to 32-way bank serialization, throttling the LSU/MIO pipeline.

Two algebraic remedies break bank aliasing:
1. **XOR swizzle (zero capacity overhead, preserves 16 B alignment):** Map logical tile coordinates $(\text{row}, \text{col}_{\text{chunk}})$ (in 16-byte chunks) to physical chunk column $\text{col}' = \text{col}_{\text{chunk}} \oplus (\text{row} \bmod W_{\text{swz}})$. Because XOR is a bijection over fixed-width bitfields, both row-major stores (`cp.async.cg.16B`) and transposed/matrix reads (`LDSM`) hit distinct banks with zero wasted SMEM bytes.
2. **+4 B / +16 B row padding (simple, costs extra SMEM):** Shift each row by 1 bank (+4 B for 32-bit loads) or 4 banks (+16 B to preserve 128-bit alignment) so successive rows rotate across banks.

Static symbolic analysis (`faial-bc` / `faial-cost` and SMT/Z3 layout solvers) models thread-index-to-bank mappings symbolically over all warp lanes, proving a strict upper bound `bank_conflict_bound == 0` and uncoalesced global access bound `ua == 0` in $< 2\text{ s}$ without exhaustive runtime search.

## Actionable Rule

1. Prefer XOR swizzle (`col_chunk ^ (row & mask)`) over row padding whenever 16-byte `cp.async` / `LDG.128` alignment or tight SMEM budgets matter; use `+4 B` (or `+16 B` for 128-bit ops) padding only when SMEM headroom is ample and index arithmetic must stay minimal.
2. Solve and verify the swizzle mask with an SMT/Z3 layout synthesizer against both the producer (store) and consumer (load/`LDSM`) thread maps.
3. Run static analysis before silicon benchmarking:
   - Prove zero SMEM bank conflicts via `faial-bc` and `faial-cost --metric bc`.
   - Prove global memory coalescing via `faial-cost --metric ua` (and `--only-writes` for epilogue stores).

## Verification & Falsifier

- Static proof gate: require `bank_conflict_bound == 0` from `faial-bc`/`faial-cost --metric bc` and expected minimum transaction count from `faial-cost --metric ua`.
- Hardware confirmation via `ncu`: verify `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum == 0` and `..._op_st.sum == 0`.
- Falsifier: if `ncu` reports non-zero bank conflicts despite a `0` static bound, check for base-pointer misalignment, dynamic SMEM offset shifts, or predicate divergence omitted from the static model.

## Pitfalls

- Using `+4 B` padding with 128-bit `cp.async` or `LDS.128` breaks 16-byte alignment (illegal address / misaligned access fault); 128-bit transfers require 16-byte-aligned row strides (`+16 B` pad or XOR swizzle on 16 B chunks).
- Fixing bank conflicts only on the load (`LDS`/`LDSM`) side while introducing bank conflicts on the write (`STS`/`cp.async`) side; verify both producer and consumer maps under the same swizzle function.
- Applying an XOR mask wider than the tile's chunk-column power-of-two width causes out-of-bounds bank wraparound across adjacent rows.
