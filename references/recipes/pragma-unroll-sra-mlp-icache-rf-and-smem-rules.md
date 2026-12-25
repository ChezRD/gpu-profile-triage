---
id: pragma-unroll-sra-mlp-icache-rf-and-smem-rules
op: cuda.kernel
bottleneck: register-pressure
backend: cuda
verdict: CONDITIONAL
source: core
evidence: empirical
confidence: high
applies_to:
  - CUDA kernels (`sm_70..sm_120a`) tuning `#pragma unroll`, `#pragma unroll N`, or `#pragma unroll 1` (`CUTE_NO_UNROLL`) across register-bound Tensor Core / `dp4a` loops, thread-local arrays, SMEM/`cp.async` pipelines, and large inner bodies
  - Kernels showing `STACK > 0` (`STL`/`LDL` local-memory spills on small arrays), `stall_long_scoreboard` on streaming `LDG` loops, `stall_no_instruction` (L0/L1 I-cache misses), or `ptxas 13+` `CALL.REL.NOINC` outlining
avoid_when:
  - "Loop is cold setup/epilogue code (<1% kernel time) with 0 stack spills and 0 I-cache pressure — do not perturb register allocation unnecessarily"
---

# `#pragma unroll` Physics: SRA Spills, Warp MLP, RF/SMEM Banks, I-Cache Cliff & `ptxas` Quirks

## Summary
`#pragma unroll` is a **six-way hardware trade-off** across Scalar Replacement of Aggregates (SRA), warp-level Memory-Level Parallelism (MLP), register-tier occupancy, Register File (RF) `.reuse` banking, SMEM/`cp.async` offset folding, and SM L0/L1 Instruction Cache capacity. Blind bare `#pragma unroll` blows past register tiers or the **~64–128 KB L1 I-cache cliff** (`+50.5%` slowdown measured on `sm_89`), while blind `#pragma unroll 1` (or even partial `#pragma unroll 4`!) on a thread-local array forces **local-memory stack spills (`STL`/`LDL`)**.

## Mechanism & Live Silicon Evidence (`sm_89` Ada @ `2535 MHz`, CUDA 13.5, `ptxas -v` + `cuobjdump -sass`)

### 1. Local Array SRA Trap: Partial Unroll STILL Spills (`float acc[8]`)
| Directive on `for (i=0; i<8; ++i) acc[i] = ...` | `REG` | `STACK` | SASS `STL / LDL` | Outcome |
|---|---:|---:|---:|---|
| **`#pragma unroll` (full)** | `39` | **`0 B`** | **`0 / 0`** | **100% SRA in registers (WIN)** |
| `#pragma unroll 4` (partial, even though `8 % 4 == 0`!) | `20` | **`32 B`** | **`2 / 2`** | **SPILLS to local memory (ANTI)** |
| `#pragma unroll 1` (disabled) | `14` | **`32 B`** | **`2 / 2`** | **SPILLS to local memory (ANTI)** |

- **Rule:** Partial unrolling (`#pragma unroll 4` on an 8-element array) **does NOT achieve SRA** because `acc[i]` remains dynamically addressed across outer chunks. For any thread-local array (`acc[N]`, `x_st_off[S]`), use **full `#pragma unroll`** on a compile-time constant trip count, explicit scalar registers, or compile-time template recursion (`CpAsyncRange<Begin, End>`).

### 2. Streaming Warp MLP vs Register-Tier Knee (`dp4a` GEMV, `64 MB > L2`, `128t`)
| Unroll Factor | `REG` | Body `LDG / IDP` | Time (ms) | Effective BW | Diagnosis |
|---|---:|---|---:|---:|---|
| `#pragma unroll 1` | `17` | `2 / 1` | `0.2827` | `237.4 GB/s` | Starved on in-flight `LDG` MLP |
| `#pragma unroll 2` | `21` | `6 / 3` | `0.2850` | `235.5 GB/s` | Insufficient latency hiding |
| `#pragma unroll 4` | `28` | `10 / 5` | `0.2665` | `251.8 GB/s` | `+6.1%`, stays `<=32` regs (`100%` occ) |
| **`#pragma unroll 8`** | **`35`** | **`18 / 9`** | **`0.2483`** | **`270.3 GB/s`** | **Sweet spot (`+13.9%`, `93.9%` of peak)** |
| `#pragma unroll 16` | `39` | `34 / 17` | `0.2613` | `256.8 GB/s` | `-5.0%` regression (`LG` queue + tail + reg pressure) |

- **Rule:** On streaming memory-bound loops, sweep `UF in {4, 8}` while watching exact architecture register plateaus (`32 / 40 / 48 / 64 / 80 / 128 / 240` regs; avoid the `88..=120 @ 256t` occupancy dead zone on `sm_86`/`sm_89`/`sm_120a`). Never blindly set `UF >= 16`.

### 3. L0 / L1 I-Cache Cliff (`16 B / SASS inst`, `128 KB` SM L1 I-Cache)
Controlled `k_icache_sweep` (`32,768` independent `FFMA/thread`, 4-way ILP, `136 CTAs x 128t`, `sm_89 @ 2535 MHz`):

| Inner Unroll | SASS Insts | `.text` Size | `ptxas` Time | Kernel Time | Delta vs Optimal |
|---|---:|---:|---:|---:|---:|
| `16` (`64` FFMA) | `120` | `1.9 KB` | `3.2 ms` | `0.0559 ms` | `+3.7%` (branch overhead) |
| `64..512` | `328..2,120` | `5.1..33.1 KB` | `7..47 ms` | `0.0545..0.0539 ms` | **Optimal plateau** |
| `1024` (`4096` FFMA) | `4,168` | `65.1 KB` | `94.7 ms` | `0.0541 ms` | Still fits `128 KB` SM L1 I-cache |
| **`2048` (`8192` FFMA)** | **`8,264`** | **`129.1 KB`** | **`134.8 ms`** | **`0.0814 ms`** | **`+50.5%` CLIFF (L1 I-cache thrash!)** |

- **Rule:** Each 128-bit SASS instruction occupies **16 B**. Keep hot loop bodies well below **64 KB (`<= 4,096` SASS insts)** — ideally `<= 1,800` insts (`~28.8 KB`) for inner GEMM/attention K-loops so all 4 SMSP L0 I-caches (`~16 KB` each) stream smoothly from the `128 KB` SM L1 I-cache with `0%` `stall_no_instruction`.

### 4. Register File Banks (`.reuse`), SMEM Banks & `cp.async` Pipelines
- **RF Banks & Operand Collector `.reuse`:** Moderate unrolling (`2x..4x`) places adjacent `IMMA`/`HMMA`/`FFMA` instructions sharing a source register side-by-side so `ptxas` sets `.reuse` bits (4 combinations on `sm_90+`, 7 on `sm_75`), cutting operand-collector RF bank conflicts (`2E+1O` vs `3E`). Over-unrolling stretches live ranges across dozens of instructions, triggering register spills or bank collisions.
- **SMEM Banks & `cp.async` Stage Folding:** Full `#pragma unroll` over `kStages` (`2`/`3`/`4`) folds `smem[stage][r][c ^ (r & 7)]` into static immediate offsets (`[R_base + 0x1000]`), eliminating `IMAD` address math and runtime-indexed `smem_off[s]` stack spills. Unrolling **does not fix** power-of-2 SMEM bank conflicts by itself — always pair it with XOR swizzling (`Swizzle<B,M,S>`) or `+4 B / +16 B` padding, and verify via `faial --mode bc` + `ncu sass-conflicts`.
- **CUTLASS / FlashAttention Split Pattern:** Use **full `#pragma unroll`** (`CUTE_UNROLL`) on inner micro-tile `mma` / `ldmatrix` / `cp.async` stage loops, and **`#pragma unroll 1`** (`CUTE_NO_UNROLL`) on heavy outer tile/epilogue loops already near the `128`/`240`-register ceiling.

### 5. Verified `nvcc` / `ptxas 13.5` Quirks & `faial` Interaction
1. **Bare `#pragma unroll` on runtime bound `i < N`:** `nvcc 13.5` emits **0 warnings** and **silently auto-unrolls 4x** (`LDG=5`, `18 regs`), contradicting the folklore that it is a no-op. To guarantee a rolled runtime loop (low register cap), write **`#pragma unroll 1`** explicitly.
2. **`#pragma unroll 1` on tiny fixed loops (`i < 4`):** `ptxas 13.5` obeys it (`LDG=1`, `BRA=2`, `10 regs`).
3. **`#pragma unroll` with `if (cond) break;` (`i < 8`):** `nvcc 13.5` still unrolls all 8 iterations into a peeled early-exit branch chain (`LDG=8`, `BRA=8`).
4. **Divergent `__shfl_*_sync` under `#pragma unroll`:** On `sm_80..sm_89`, `ptxas 13+` outlines divergent shuffles into spilling `CALL.REL.NOINC -> RET.REL.NODEC` trampolines — hoist `shfl.sync` outside divergent branches first, or cap unroll.
5. **Formal DRF (`faial-drf`):** Compute double-buffer slots from the loop counter (`int cur = step & 1; int nxt = cur ^ 1;`) instead of loop-carried mutable `cur = nxt` so `faial-drf` proves DRF cleanly without `[CIDD]` over-approximation.

## Actionable Rule & Decision Matrix
| Loop Class | Recommended Directive | Target Metric / Gate |
|---|---|---|
| Thread-local array `acc[N]` (`N <= 16`) | **`#pragma unroll`** (full ONLY) | `STACK == 0 B`, `STL/LDL == 0` |
| `cp.async` / `mbarrier` `kStages` (`2..4`) & `mma` micro-tile | **`#pragma unroll`** (full) | Immediate `[R+imm]` SMEM offsets, `0` BC |
| Streaming `LDG` / `dp4a` / elementwise K-loop | **`#pragma unroll 4`** or **`8`** | Peak DRAM BW, stay under next reg plateau |
| Heavy outer tile loop / register-saturated epilogue (`REG >= 120`) | **`#pragma unroll 1`** (`CUTE_NO_UNROLL`) | `STACK == 0 B`, `.text <= 64 KB` (`<= 4096` insts) |
| Divergent loop containing `__shfl_*_sync` | Hoist `shfl.sync` uniform FIRST, else cap `1..4` | `0` `SHFL_TRAMPOLINE_SPILL` / `CALL.REL.NOINC` |

## Verification
- `gpu_diag.py ptxas-matrix <file.cu> --archs sm_80,sm_86,sm_89,sm_90a,sm_100a,sm_120a`: confirm `STACK=0B`, `STL/LDL=0`, `0` `SHFL_TRAMPOLINE_SPILL`, and `text_kb <= 64.0 KB` (no `ICACHE_BLOAT_RISK`).
- `gpu_diag.py hygiene <src> --strict`: check `UNROLL-01` (`#pragma unroll 1` on local array) and `UNROLL-02` (unrolled divergent `shfl.sync`).
- `gpu_diag.py ncu-capture` + `triage`: check `SPILL_BOUND`, `ICACHE_FETCH_STALL` (`stall_no_instruction > 5%`), and `MEMORY_LATENCY_BOUND` (`stall_long_scoreboard`).

## Related Recipes
- [zero-stack-local-spill-ban](zero-stack-local-spill-ban.md)
- [ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap](ptxas-warpsync-shfl-trampoline-outlining-and-stl-spill-trap.md)
- [sass-lsu-shfl-vs-lds-and-rf-parity-rules](sass-lsu-shfl-vs-lds-and-rf-parity-rules.md)
- [cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook](cute-swizzle-bms-xor-and-ldmatrix-stmatrix-cookbook.md)
