#!/usr/bin/env python3
"""Single-GPU stress test aimed at shaking out an intermittent GPU/PCIe fault.

Launched inside a container that sees exactly one GPU, so the target GPU is
always cuda:0. Runs, in a tight loop:

  * compute   - large bf16 matmuls (drives power draw and temperature), each
                result compared bit for bit with a reference computed at start
  * pcie      - repeated pinned host<->device copies, byte-for-byte verified
                (the fault we saw was a fatal PCIe AER, so this is the key part).
                The copies run on their own CUDA stream, so the bus carries
                traffic while the matmuls are executing.
  * vram      - heavy profile only: most of the free VRAM is filled with random
                int64 chunks whose sums are recorded. Every iteration a few
                chunks are inverted in place and their sums checked again, so a
                flipped bit anywhere in the filled memory fails the run.

Profiles:

  standard  matmul 8192^2, 1024 MB PCIe buffer, no VRAM fill (a few GB of VRAM)
  heavy     matmul 16384^2, 4096 MB PCIe buffer, 90% of free VRAM filled

Exits non-zero if any data mismatch is seen or CUDA raises. Watch alongside the
gpu-health logger so a kernel Xid/AER during the run is captured with timing.
"""
from __future__ import annotations

import argparse
import math
import sys
import time

PROFILES = {
    "standard": {"matmul": 8192, "pcie_mb": 1024, "fill_frac": 0.0},
    "heavy": {"matmul": 16384, "pcie_mb": 4096, "fill_frac": 0.90},
}

CHUNK_ELEMS = 1 << 27  # int64 elements per VRAM chunk, 1 GiB
CHUNKS_PER_ITER = 4
REPORT_SECONDS = 10
MAX_MATMULS_PER_ITER = 512


def wrap_int64(value: int) -> int:
    return (value + 2**63) % 2**64 - 2**63


def say(msg: str) -> None:
    print(f"[stress] {msg}", flush=True)


def run(args: argparse.Namespace, torch) -> int:
    dev = torch.device("cuda:0")
    n = args.matmul
    say(f"device: {torch.cuda.get_device_name(0)}")
    say(f"plan: {args.minutes} min | profile {args.profile} | matmul {n}^2 bf16 | "
        f"pcie {args.pcie_mb} MB pinned | vram fill {args.fill_frac:.0%} of free")

    say("phase: allocating matmul operands")
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    c = torch.empty(n, n, device=dev, dtype=torch.bfloat16)
    c_ref = a @ b
    neq = torch.empty(n, n, device=dev, dtype=torch.bool)
    bad = torch.zeros((), device=dev, dtype=torch.int64)

    # A matmul with the same inputs should give the same bits every time. If
    # this build does not, fall back to a NaN/Inf check so the test cannot
    # report corruption that is only run-to-run variation.
    torch.matmul(a, b, out=c)
    bitwise = bool(torch.equal(c, c_ref)) and bool(torch.isfinite(c_ref).all())
    if not bitwise:
        say("note: matmul is not bit-reproducible here, checking for NaN/Inf only")

    def matmul_check() -> None:
        torch.matmul(a, b, out=c)
        if bitwise:
            torch.ne(c, c_ref, out=neq)
            bad.add_(neq.any())
        else:
            bad.add_((~torch.isfinite(c)).any())

    say(f"phase: allocating {args.pcie_mb} MB pinned host buffers")
    elems = args.pcie_mb * 1024 * 1024 // 4
    host = torch.randn(elems, dtype=torch.float32).pin_memory()
    ref = host.clone()
    dev_buf = torch.empty(elems, dtype=torch.float32, device=dev)
    back = torch.empty(elems, dtype=torch.float32).pin_memory()
    copy_stream = torch.cuda.Stream(device=dev)

    def pcie_roundtrip() -> bool:
        with torch.cuda.stream(copy_stream):
            dev_buf.copy_(host, non_blocking=True)
            back.copy_(dev_buf, non_blocking=True)
        copy_stream.synchronize()
        return bool(torch.equal(back, ref))

    chunks = []
    sums = []
    if args.fill_frac > 0:
        free, _ = torch.cuda.mem_get_info()
        target = int(free * args.fill_frac)
        if args.fill_gb is not None:
            target = min(target, int(args.fill_gb * 2**30))
        count = target // (CHUNK_ELEMS * 8)
        say(f"phase: filling {count} GiB of VRAM with a checksummed pattern")
        for i in range(count):
            chunk = torch.randint(-2**62, 2**62, (CHUNK_ELEMS,), dtype=torch.int64,
                                  device=dev)
            chunks.append(chunk)
            sums.append(int(chunk.sum()))
            if (i + 1) % 16 == 0:
                say(f"phase: filled {i + 1}/{count} GiB")

    # Queue enough matmuls per iteration to keep the GPU computing for as long
    # as one PCIe roundtrip and its CPU-side compare take.
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(3):
        matmul_check()
    torch.cuda.synchronize()
    matmul_s = (time.time() - t) / 3
    t = time.time()
    pcie_ok = pcie_roundtrip()
    io_s = time.time() - t
    per_iter = max(1, min(MAX_MATMULS_PER_ITER, math.ceil(io_s / max(matmul_s, 1e-6))))
    say(f"calibration: matmul {matmul_s * 1000:.1f} ms, pcie roundtrip+verify "
        f"{io_s:.2f} s, {per_iter} matmuls per iteration")

    errors = int(bad)
    if not pcie_ok:
        say("ERROR: PCIe roundtrip data mismatch (corruption!)")
        errors += 1
    bad_seen = int(bad)

    end = time.time() + args.minutes * 60
    t0 = time.time()
    last_report = t0
    iters = 0
    matmuls = 0
    bytes_moved = 0
    next_chunk = 0
    chunk_checks = 0

    say("phase: running")
    while time.time() < end:
        for _ in range(per_iter):
            matmul_check()
        matmuls += per_iter

        if not pcie_roundtrip():
            say("ERROR: PCIe roundtrip data mismatch (corruption!)")
            errors += 1
        bytes_moved += host.element_size() * host.nelement() * 2

        for _ in range(min(CHUNKS_PER_ITER, len(chunks))):
            i = next_chunk
            next_chunk = (next_chunk + 1) % len(chunks)
            chunks[i].bitwise_not_()
            sums[i] = wrap_int64(-sums[i] - CHUNK_ELEMS)
            got = int(chunks[i].sum())
            chunk_checks += 1
            if got != sums[i]:
                say(f"ERROR: VRAM chunk {i} checksum mismatch (corruption!)")
                errors += 1
                sums[i] = got

        bad_now = int(bad)
        if bad_now != bad_seen:
            say(f"ERROR: {bad_now - bad_seen} matmul result(s) differ from the reference")
            errors += bad_now - bad_seen
            bad_seen = bad_now

        iters += 1
        now = time.time()
        if now - last_report >= REPORT_SECONDS:
            last_report = now
            dt = now - t0
            sweeps = chunk_checks / len(chunks) if chunks else 0.0
            say(f"t={int(dt):5d}s iters={iters:5d} matmuls={matmuls:7d} "
                f"pcie={bytes_moved / dt / 1e9:5.1f} GB/s vram_fill={len(chunks)}G "
                f"vram_sweeps={sweeps:.1f} errors={errors}")

    dt = time.time() - t0
    say(f"DONE t={int(dt)}s iters={iters} matmuls={matmuls} errors={errors}")
    if errors:
        say("RESULT: FAILED: data integrity errors detected")
        return 1
    say("RESULT: PASSED: no data errors (also check the health log for kernel "
        "Xid/AER during this window)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="standard")
    ap.add_argument("--matmul", type=int, help="NxN matmul size (overrides the profile)")
    ap.add_argument("--pcie-mb", type=int, help="PCIe buffer size in MB (overrides the profile)")
    ap.add_argument("--fill-frac", type=float,
                    help="share of free VRAM to fill and verify (overrides the profile)")
    ap.add_argument("--fill-gb", type=float, help="upper limit for the VRAM fill in GiB")
    args = ap.parse_args()
    for key, value in PROFILES[args.profile].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    try:
        import torch
    except ImportError:
        print("torch not available in this environment", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("CUDA not available", file=sys.stderr)
        return 2

    try:
        return run(args, torch)
    except RuntimeError as exc:
        say(f"RESULT: FAILED: CUDA raised: {str(exc).splitlines()[0]}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
