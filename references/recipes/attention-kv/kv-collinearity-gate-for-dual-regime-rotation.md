# `kv-collinearity-gate-for-dual-regime-rotation`

- **Op:** `kv-cache`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `any`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Unconditional Hadamard rotation raises quantization error (`+8.1%` NMSE) on untied-projection KV caches while cutting it `2.21×` on tied-KV MoE caches; a 0-byte online per-channel collinearity gate $c_{kv} \gtrless 0.50$ selects the optimal basis per 256-token block.

## Mechanism & Math
Across architectures, global KV layers fall into two distinct geometric regimes:
1. **Untied KV ($W_K \neq W_V$)**: Key channels exhibit persistent, stationary channel-wise energy disparity (prefix-vs-future log-energy Pearson $r = 0.82$), so unrotated per-channel key quantization isolates hot channels without contaminating quiet channels; rotating $K$ smears hot channels and raises attention output NMSE (`+8.1%`).
2. **Tied KV ($W_K = W_V$, e.g., shared-KV MoEs)**: K and V share aligned high-kurtosis spikes whose residuals perturb downstream sparse MoE router margins; orthogonal Walsh-Hadamard rotation equalizes kurtosis across both `K` and `V` (`2.21×` lower NMSE).
Define the 0-byte blockwise collinearity scalar over a $N$-token block:
$$c_{kv}(K, V) = \frac{1}{d} \sum_{j=1}^d \frac{|\sum_{t=1}^N K_{t,j} V_{t,j}|}{\sqrt{(\sum_t K_{t,j}^2)(\sum_t V_{t,j}^2) + \varepsilon}}$$
Untied blocks cluster in $[0.09, 0.30]$ while tied blocks cluster in $[0.77, 0.82]$, cleanly separated around $c_{kv} = 0.50$.

## Actionable Rule
Before compressing evicted KV history blocks (`N=256`, retaining `S_sink >= 32` + `W_rec >= 96` in BF16), compute $c_{kv}$ once at block eviction: route $c_{kv} < 0.50$ to unrotated per-channel K / per-token V quantization, and $c_{kv} \ge 0.50$ to Hadamard-rotated candidate evaluation (`1 bit` rotation bitmap per block). Do **not** deploy unfused online PAV/bit-plane decompression for single-request decode latency—only use when VRAM capacity / batch concurrency is the bottleneck or paired with a fused unpacker.

## Verification & Falsifier
- Empirical probe: confirmed clean separation $c_{kv} = \mathbf{0.049}$ (untied heterogeneous channels) vs $c_{kv} = \mathbf{0.994}$ (tied shared kurtosis).
- Empirical long-context evaluations confirm `2.84×–5.33×` lower NMSE vs uniform 2-bit per-channel/token KV at 384 B/tok/head and `-30.4%` MoE router L1 drift.

## Pitfalls
- Must retain exact BF16 sinks + recent FIFO window (`|Warm| >= 96`) and apply K-mean removal if rotating at `<= 4` bits.
