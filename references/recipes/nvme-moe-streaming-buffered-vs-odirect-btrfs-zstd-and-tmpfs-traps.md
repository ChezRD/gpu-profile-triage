# `nvme-moe-streaming-buffered-vs-odirect-btrfs-zstd-and-tmpfs-traps`

- **Op:** `storage.nvme-stream`
- **Bottleneck:** `io-bandwidth`
- **Backend:** `any`
- **Verdict:** `CONDITIONAL`
- **Source:** `kb`
- **Hook:** For 3rd-tier NVMe MoE expert streaming under strict `cgroup v2` RAM caps, Linux buffered page-cache I/O beats true `O_DIRECT` by `+45%` to `+194%` (`0` OOMs) because hot experts stay warm in the page cache; conversely, never benchmark storage in `/tmp` or assume `O_DIRECT` bypasses RAM without checking `findmnt` and `mincore()`, because `btrfs compress=zstd` silently falls back to buffered page cache on compressed extents and Linux `>= 6.6` `tmpfs` silently accepts `O_DIRECT` (`rc=0`).

## Mechanism & Math
1. **Buffered page cache vs. true `O_DIRECT` depends strictly on working-set reuse:**
   - **MoE expert streaming (high temporal reuse):** Even when a 58 GiB checkpoint exceeds RAM, active experts exhibit strong session locality. Under Linux `cgroup v2` hard caps (`MemoryMax` with `MemorySwapMax=0`), the kernel automatically reclaims cold file pages while keeping hot experts resident in page cache — eliminating repeated physical NVMe reads without triggering OOM.
   - **Massive sparse lookup/n-gram tables (`~0%` per-request row reuse):** Buffered reads pollute the page cache with one-shot pages and evict pinned/hot weights; true `O_DIRECT` avoids cache pollution and cuts copy overhead.
2. **Silent `btrfs` `compress=zstd` + CoW traps (default on modern Linux distros):**
   - `btrfs` compresses data in up to `128 KiB` extents. On compressed extents, **`O_DIRECT` reads silently fall back to buffered page-cache decompression**, causing unexpected RAM/cgroup page-cache growth and CPU zstd decompression spikes on random page faults.
   - Quantized checkpoints (`Q4`/`IQ2`/`IQ3`) already have high entropy (`~1–5%` zstd savings), whereas BF16/FP16 tensors compress moderately and trigger `128 KiB` read amplification + CPU decompression overhead during cold `mmap` page faults.
   - Setting `chattr +C` (`nodatacow`, must be applied to an empty file or directory before writing) disables CoW, checksums, and transparent compression, restoring true page-cache-bypassing `O_DIRECT` and zero-decompression `mmap`.
3. **Never benchmark disk/NVMe in `/tmp` & Linux `>= 6.6` `tmpfs` `O_DIRECT` trap:**
   - `/tmp` may be mounted on `tmpfs` (RAM speed, fake I/O), a slow secondary disk, or `btrfs compress=zstd` (silent buffered fallback).
   - Since Linux `6.6`, `shmem_file_open()` sets `FMODE_CAN_ODIRECT`, so opening a file on `tmpfs` (`/dev/shm`) with `O_DIRECT` **succeeds (`rc=0`)** as a buffered no-op instead of returning `EINVAL` — breaking CI unit tests that relied on `/dev/shm` to trigger `O_DIRECT` fallback paths.

## Actionable Rule
1. **Use buffered page-cache reads as the default for NVMe MoE expert streaming** (keep `--direct` opt-in for `~0%`-reuse sparse n-gram tables). Enforce memory safety via `cgroup v2` `MemoryMax` + `MemorySwapMax=0` and inspect `mincore()` plus `/proc/self/io` `read_bytes` to distinguish physical NVMe traffic from page-cache hits.
2. **Audit the mount before any storage benchmark or `O_DIRECT` deployment:** Never test in `/tmp` blindly; run `findmnt -no TARGET,FSTYPE,OPTIONS` on the actual checkpoint directory. On `btrfs` with `compress=zstd`, place model files requiring deterministic `O_DIRECT` or zero-decompression `mmap` in a `chattr +C` (`nodatacow`) directory created before writing the weights.
3. **Report all 4 memory metrics separately:** Always report pinned RAM, process RSS, `cgroup v2` `MemoryMax`, and OS page cache residency (`mincore()`) before and after every cold-cache run (evicting via `posix_fadvise(POSIX_FADV_DONTNEED)`).

## Verification & Falsifier
- **Evidence (multi-source + live Linux `7.3.9` NVMe `btrfs compress=zstd:3` probe):**
  - `58 GiB` MoE GGUF under `systemd-run` `cgroup v2` (`mincore() = 0.00%` cold start, `MemorySwapMax=0`): buffered page cache beat `O_DIRECT` by **`+45%` to `+66%`** at `MemoryMax=8G` (`4.80–6.01` vs. `3.16–3.89 tok/s`) and **`+78%` to `+92%`** at `MemoryMax=24G` (`7.75–9.10` vs. `3.98–4.81 tok/s`) with `0` OOM kills.
  - **Live Linux `7.3.9` host verification:** `open("/dev/shm/...", O_DIRECT)` returned `rc=0` (confirmed `FMODE_CAN_ODIRECT` on `tmpfs`). On `/dev/nvme0n1p2` (`btrfs rw,noatime,compress=zstd:3`), `200 × 1 MiB` reads (`75%` hot-16 / `25%` cold-112, `128 MiB` BF16-like compressible file, `mincore = 0.0%` cold start):
    - `CoW + compress=zstd:3`: `O_DIRECT` silently filled page cache (`mincore 0.0% -> 45.3%`, `546.6 ms` vs. `493.6 ms` buffered).
    - `NOCOW (chattr +C)`: true `O_DIRECT` bypassed page cache (`mincore 0.0% -> 0.8%`) and took **`1,719.0 ms`** vs. **`584.7 ms`** buffered (**`2.94×`** buffered speedup on hot-skewed MoE reads).
    - `0%`-reuse sparse random reads (`256` unique `1 MiB` rows): `O_DIRECT` beat buffered **`1.08×`** (`288.0 ms` vs. `311.7 ms`, `0.87` vs. `0.80 GiB/s`) without polluting page cache.
- **Falsifier:** Measure cold `mincore() == 0.00%` throughput, post-run `mincore()`, and `/proc/self/io` `read_bytes` on the target filesystem (`findmnt` verified). If `mincore()` rises during an `O_DIRECT` test, the filesystem (`btrfs` compression or `tmpfs`) silently fell back to buffered I/O. If per-request reuse is `< 5%`, switch that specific table to true `O_DIRECT` on `ext4`/`xfs`/`chattr +C`.

## Pitfalls
- Running `chattr +C` on an already-written `btrfs` file has **no effect** on existing extents; the `+C` attribute must be set on the directory or empty file before copying/writing the weights.
- Testing cold NVMe streaming without `posix_fadvise(POSIX_FADV_DONTNEED)` + `mincore()` verification silently measures RAM speed instead of NVMe speed.
