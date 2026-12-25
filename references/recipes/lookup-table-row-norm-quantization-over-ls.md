# `lookup-table-row-norm-quantization-over-ls`

- **Op:** `embedding.lookup`
- **Bottleneck:** `accuracy-parity`
- **Backend:** `cuda`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** Compressing N-gram lookup tables to 2–4 bits per element in an independent per-row layout shrinks `203 GB -> 51 GB` (`1.65×` faster PCIe selective lookup than tiled layouts), provided per-row scales restore the original embedding L2 norm ($s_{\text{norm}}$) rather than least-squares MSE ($s_{\text{LS}}$), which shrinks norms and worsens output KL.

## Mechanism & Math
Unlike dense weight matrices (which are read sequentially in large tiles), hashed conditional-memory tables exhibit sparse, row-granular random access (`~24–48` discrete rows/token). Two quantization invariants govern both serving speed and output fidelity:
1. **Row-wise Independent Layout vs. Tiled Codebooks:** Tiling weights across multiple rows forces a PCIe/HBM reader to fetch larger windows or touch multiple blocks per requested row. Storing each compressed row as an independent contiguous record (`2-bit` trellis/VQ codes + `BF16` per-row scale) cuts PCIe selective lookup latency by **`1.65×`** (`6.54` vs `10.78 ms` for `4096 × 48` rows) and allows `4×` smaller GPU footprint (`50.7 -> 12.7 GB/GPU`).
2. **Norm-Restoring Scale vs. Least-Squares MSE Scale:** For a quantized vector $\hat{q}$ approximating embedding row $r$, least-squares scaling $s_{\text{LS}} = \langle r, \hat{q} \rangle / \|\hat{q}\|_2^2$ minimizes $\|r - s\hat{q}\|_2^2$ by shrinking the norm whenever $\cos(r, \hat{q}) < 1$ ($s_{\text{LS}} = \cos(r, \hat{q}) \cdot \|r\|_2 / \|\hat{q}\|_2$). In residual-gated lookup layers, norm attenuation biases the gate and increases downstream output KL across all tested models; restoring exact row energy via $s_{\text{norm}} = \|r\|_2 / \|\hat{q}\|_2$ lowers KL consistently at identical bit storage.

## Actionable Rule
1. Pack compressed lookup tables (`2–4` bpp) row-independently (`1` contiguous record + `1` BF16/FP16 scale per row) so selective gathers over HBM or PCIe never overfetch adjacent rows.
2. Compute per-row dequantization scale as $s_{\text{norm}} = \|r\|_2 / \|\hat{q}\|_2$ (with `1e-8f` zero guard) instead of least-squares $s_{\text{LS}}$.
3. At `4`-bit precision, expect `>99%` of full-precision lookup gain (`-75%` memory); below `2` bits, verify downstream task sensitivity (factual retrieval degrades faster than reading comprehension).

## Verification & Falsifier
- **Probe (FP64 ref, `D=128`, 2-bit codes):** $s_{\text{LS}} = 0.9815$ yielded `L2 = 4.0157` with **`-6.7%` norm shrinkage** (`norm_ratio = 0.9327`), whereas $s_{\text{norm}} = 1.0523$ yielded `norm_ratio = 1.0000` (`L2 = 4.0850`). Measured across three N-gram models, $s_{\text{norm}}$ beats $s_{\text{LS}}$ in 6-domain geometric-mean KL (`0.0401` vs `0.0404`, `0.0327` vs `0.0349`, `0.0426` vs `0.0462`) at identical `2.06–2.10` bpp.
- **Falsifier:** Compare 6-domain output KL and row L2 norm ratio against FP16/FP8 table; reject any quantizer with $|\|\hat{r}\|_2 / \|r\|_2 - 1| > 0.02$ or KL spike on factual entity prompts.

## Pitfalls
- Adding within-row Hadamard rotation on 2-bit lookup tables adds online transform ALU/overhead while providing no resolved KL benefit over unrotated shared trellis + norm restoration.
- Mixing per-layer hash tables onto separate NVMe pages causes `~53×` page overfetch (`576` pages for `44.7 KB` useful bytes); pack co-accessed slots cleanly when disk-backed.
