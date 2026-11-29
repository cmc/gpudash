#!/usr/bin/env python3
"""Single-GPU stress test aimed at shaking out an intermittent GPU/PCIe fault.

Launched inside a container started with --gpus '"device=N"', so the target GPU
is always cuda:0. Runs, in a tight loop:

  * compute   - large bf16 matmuls (drives power draw and temperature)
  * pcie      - repeated pinned host<->device copies, byte-for-byte verified
                (the fault we saw was a fatal PCIe AER, so this is the key part)
  * integrity - checks matmul output for NaN/Inf and PCIe roundtrips for
                corruption, so a *silently* bad card fails the run

Exits non-zero if any data mismatch / NaN is seen. Watch alongside the
gpu-health logger so a kernel Xid/AER during the run is captured with timing.
"""
from __future__ import annotations

import argparse
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--matmul", type=int, default=8192, help="NxN matmul size")
    ap.add_argument("--pcie-mb", type=int, default=1024, help="PCIe buffer size (MB)")
    args = ap.parse_args()

    try:
        import torch
    except ImportError:
        print("torch not available in this environment", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("CUDA not available", file=sys.stderr)
        return 2

    dev = torch.device("cuda:0")
    print(f"[stress] device: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"[stress] plan: {args.minutes} min | matmul {args.matmul}^2 bf16 | "
          f"pcie {args.pcie_mb} MB pinned", flush=True)

    n = args.matmul
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)

    elems = args.pcie_mb * 1024 * 1024 // 4
    host = torch.randn(elems, dtype=torch.float32).pin_memory()
    ref = host.clone()
    dev_buf = torch.empty(elems, dtype=torch.float32, device=dev)
    back = torch.empty(elems, dtype=torch.float32).pin_memory()

    end = time.time() + args.minutes * 60
    t0 = time.time()
    iters = 0
    bytes_moved = 0
    errors = 0

    while time.time() < end:
        c = a @ b
        if not torch.isfinite(c.float().sum()):
            print("[stress] ERROR: non-finite value in matmul output", flush=True)
            errors += 1

        dev_buf.copy_(host, non_blocking=True)
        back.copy_(dev_buf, non_blocking=True)
        torch.cuda.synchronize()
        bytes_moved += host.element_size() * host.nelement() * 2
        if not torch.equal(back, ref):
            print("[stress] ERROR: PCIe roundtrip data mismatch (corruption!)",
                  flush=True)
            errors += 1

        iters += 1
        if iters % 10 == 0:
            dt = time.time() - t0
            gbps = bytes_moved / dt / 1e9
            free, total = torch.cuda.mem_get_info()
            print(f"[stress] t={int(dt):5d}s iters={iters:5d} "
                  f"pcie={gbps:5.1f} GB/s vram_free={free/1e9:.1f}G "
                  f"errors={errors}", flush=True)

    dt = time.time() - t0
    print(f"[stress] DONE t={int(dt)}s iters={iters} errors={errors}", flush=True)
    if errors:
        print("[stress] RESULT: FAILED — data integrity errors detected", flush=True)
        return 1
    print("[stress] RESULT: PASSED — no data errors (also check the health log "
          "for kernel Xid/AER during this window)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
