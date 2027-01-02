---
id: device-lease-wrapper-inverts-lock-order
op: e2e.pipeline
technique: canonical-lock-hierarchy-discipline
bottleneck: scheduling
hardware: GPU (architecture-agnostic, multi-process POSIX host)
regime: concurrent multi-worker benchmarking or measurement sharing exclusive GPU device leases
verdict: ANTI
effect: Wrapping a tool that acquires its own internal device lock with an outer second lock inverts the global canonical acquisition order, triggering silent ABBA deadlocks where all contending processes stall at 0.0% CPU.
model-scope: any
preconditions: Multiple concurrent processes serialize exclusive GPU access via POSIX file locks (flock); a child executable acquires one of those locks internally
failure-modes: Re-locking an already-held path in a child process self-deadlocks due to per-open-file-description flock semantics; substituting only the secondary lock in a parent wrapper reverses global lock order and causes cross-process ABBA deadlock
---

## Hardware & Mathematical Mechanism
Two POSIX kernel and concurrency primitives combine to create an unavoidable deadlock whenever an outer wrapper tries to layer locking around a self-locking child process:

1. **Open-file-description affinity of `flock(2)`:** Unlike POSIX `fcntl` record locks (which are per-process), `flock(2)` binds to the kernel **open file description** (`struct file`). When a parent holds `flock` on path $L_A$ and spawns a child that calls `open(L_A)` and `flock()`, the child receives a *new* open file description and blocks indefinitely on its parent's lock—even if it inherited the parent's file descriptor.
2. **Global lock-order inversion (ABBA):** Suppose all well-behaved lanes acquire a canonical multi-lock pair in strict lexicographical path order $L_A \prec L_B$. Because Fact 1 prevents a wrapper around a child that internally acquires $L_A$ from pre-holding $L_A$, wrapping the child with only $L_B$ forces the runtime acquisition order:
   $$\text{Wrapped process: } L_B \to L_A \qquad \text{vs.} \qquad \text{Standard lane: } L_A \to L_B$$
   Under concurrency, Process 1 holds $L_A$ waiting on $L_B$, while Process 2 holds $L_B$ waiting on $L_A$.

Both processes sleep in kernel `flock` wait queues at `0.0%` CPU with empty output directories—indistinguishable from normal queue wait without inspecting open file descriptors.

## Actionable Rule
1. Never wrap an executable that acquires its own internal device lock $L_A$ inside an outer lock wrapper holding a higher-ordered lock $L_B$.
2. Invoke self-locking executables directly so their internal blocking lock serves as the queue, or refactor lock ownership so a single coordinator acquires all locks in strict canonical sorted order $L_A \prec L_B$ before running lock-free workers.
3. For timing measurements requiring mutual exclusion across multiple lock domains, enforce the complete canonical lock pair from a single owner; only relax to a single lock for purely deterministic, non-timed functional parity checks.

## Verification & Falsifier
- Inspect suspect stalled runs with `lsof -p <pid>` across all active GPU workers: if every lock holder is at `0.0%` CPU and two processes show mirrored held/waiting lock descriptors (`fd A held, fd B waiting` vs `fd B held, fd A waiting`), an ABBA deadlock is proven.
- Verify lock-nesting safety with a 2-process fork test before deploying any new lease wrapper.

## Pitfalls
- Adding an acquisition timeout to the outer wrapper only bounds acquisition of $L_B$; it cannot time out or unwind the child process's blocking acquisition of $L_A$.
- Compromising on "drop $L_A$ from the wrapper to avoid self-deadlock, keep $L_B$" converts an obvious immediate self-deadlock into an intermittent cross-process ABBA deadlock that halts every other lane on the host.
