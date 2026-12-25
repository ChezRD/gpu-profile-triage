---
id: mlx-commit-policy-helps-only-long-context
op: e2e.pipeline
technique: command-buffer-commit-threshold-tuning
bottleneck: scheduling
hardware: Apple Silicon unified-memory GPU (M5-class, 80-core, 96 GB)
regime: single-batch (B=1) speculative verify (L=3) with split async submission every 4 layers at short (1K) vs long (100K) context
verdict: CONDITIONAL
effect: Loosening command-buffer commit thresholds gives ~0% gain at 1K context (-0.18% best, others +0.6..+3.4%) as host build savings (-3.6 ms) are erased by delayed GPU start (+2.9 ms wait), yields -1.95% cycle time at 100K (20.00 -> 19.61 ms) at +4.2 GB peak RAM, and triggers severe swap (91.4 GB peak, 539 s TTFT) if unbounded.
model-scope: any
preconditions: Lazy GPU runtime batches operations into command buffers flushed on op-count or byte-volume thresholds; runtime initializes commit limits once at device creation; decode loop already uses split asynchronous submissions
failure-modes: Setting commit thresholds after device initialization is a silent no-op; large buffers starve GPU/host pipelining at short contexts; unbounded thresholds pin huge intermediate tensors until sync and exhaust unified memory into OS swap
---

## Hardware & Mathematical Mechanism
A lazy GPU command runtime encodes queued operations into a command buffer and commits it to the hardware queue whenever either queued operation count exceeds $N_{\text{max}}$ or intermediate working bytes exceed $M_{\text{max}}$. Because the GPU cannot begin executing commands inside a buffer until it is committed, varying $(N_{\text{max}}, M_{\text{max}})$ trades host encoding overhead against host-GPU pipeline overlap and peak intermediate memory residency:
$$t_{\text{step}} = t_{\text{host\_build\_first\_buf}} + \max(t_{\text{host\_build\_rest}},\, t_{\text{GPU}}) + t_{\text{commit\_overhead}}$$

Empirical sweep across `14` configurations on an 80-core unified-memory GPU (`96 GB`, `B=1`, `L=3` verify split every 4 layers):
- **Short context (`1K`):** Default policy wins or ties everything (best `M_max = 400 MB`: `-0.18%`; other configs regressed `+0.6%` to `+3.4%`). Larger buffers cut host build time (`12.4 -> 8.8 ms`, `-3.6 ms`) but forced the GPU to wait longer for buffer submission (`1.7 -> 4.6 ms`, `+2.9 ms`), canceling out. Inter-command-buffer idle (`+0.98 ms/cycle`) is **not** closed by loosening commit limits.
- **Long context (`100K`):** Each layer chunk carries large KV-attention GPU work that masks delayed commits, so `M_max = 400 MB` reduced cycle time by `-1.95%` (`20.00 -> 19.61 ms`, `4/4` interleaved pairs `-1.5%` to `-2.8%`) with flat TTFT, while increasing peak memory by `+4.2 GB` (`39.57 -> 43.75 GB`).
- **Unbounded commit policy:** Keeping intermediates alive across an entire unsplit prefill/step drove peak RAM to `91.4 GB` on a `96 GB` machine and triggered OS swap (`539 s` TTFT).

## Actionable Rule
1. Do not tune command-buffer commit thresholds expecting to recover inter-buffer idle gaps on short-context, split-submitted decode loops (either GPU-bound or host-bound regimes showed no short-context win).
2. Only consider increasing the byte commit cap (e.g., to `~400 MB`) for long-context workloads (`>= 64K-100K`) on hosts with ample unified-memory headroom (`+4-5 GB` margin).
3. **Never** use unbounded commit policies in production; always cap intermediate byte accumulation to bound peak RAM and prevent swap cliffs.
4. Configure commit thresholds strictly prior to GPU device initialization, sweeping in fresh interleaved processes while logging both latency and peak physical memory.

## Verification & Falsifier
- Measure both host command-encoding time and GPU wait time alongside peak physical RSS (`GB`) across short (`1K`) and long (`100K`) contexts in fresh processes.
- Verify bit-exact token parity across all commit configurations and confirm `peak_RAM + safety_margin < physical_RAM`.

## Pitfalls
- Modifying runtime commit thresholds after the GPU device singleton has already initialized silently leaves the default policy active, invalidating the sweep.
- Optimizing solely on a `96 GB` host masks a `+4.2 GB` peak memory jump that can force eviction or OOM on `32-64 GB` machines.
