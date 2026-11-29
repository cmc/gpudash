#!/usr/bin/env python3
"""Watch for NVIDIA GPU faults and log them with timestamps.

Runs as a systemd service and writes two files under /var/log/gpu-health/:

  events.log  - noteworthy kernel messages (Xid, PCIe AER, NVRM GSP/heartbeat,
                "fell off the bus", link down) plus any nvidia-smi "cannot
                determine device handle" errors, each stamped with the local time.
  status.csv  - a periodic per-GPU snapshot (util, VRAM, temp, power, p-state,
                PCIe link gen/width, active throttle reasons, ECC error counts)
                so a fault can be correlated with what led up to it.

The point is to catch an *intermittent* GPU/PCIe fault: capture exactly when it
happens and what the cards were doing just before.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from datetime import datetime, timezone

LOG_DIR = os.environ.get("GPU_HEALTH_DIR", "/var/log/gpu-health")
EVENTS = os.path.join(LOG_DIR, "events.log")
STATUS = os.path.join(LOG_DIR, "status.csv")
SAMPLE_SECONDS = int(os.environ.get("GPU_HEALTH_INTERVAL", "20"))
MAX_BYTES = 50 * 1024 * 1024

# Kernel lines worth keeping.
KERNEL_KEEP = re.compile(
    r"Xid|AER|fell off|recovery action|Heartbeat|GSP RM|LibOS|broken device|"
    r"link is down|nvlink|NVRM:.*(error|fail|timed out|Bad)", re.IGNORECASE)

STATUS_FIELDS = (
    "index,pci.bus_id,utilization.gpu,memory.used,memory.total,temperature.gpu,"
    "power.draw,pstate,pcie.link.gen.current,pcie.link.width.current,"
    "clocks_throttle_reasons.active,ecc.errors.uncorrected.aggregate.total"
)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rotate(path: str) -> None:
    try:
        if os.path.exists(path) and os.path.getsize(path) > MAX_BYTES:
            os.replace(path, path + ".1")
    except OSError:
        pass


def log_event(line: str) -> None:
    _rotate(EVENTS)
    with open(EVENTS, "a") as f:
        f.write(f"{now()}  {line.rstrip()}\n")
        f.flush()


def seed_from_journal() -> None:
    """Record any faults already in the current/previous boot for the record."""
    for boot, label in (("-1", "PREV-BOOT"), ("0", "THIS-BOOT")):
        try:
            r = subprocess.run(
                ["journalctl", "-k", "-b", boot, "-o", "short-iso", "--no-pager"],
                capture_output=True, text=True, timeout=30)
        except (subprocess.SubprocessError, OSError):
            continue
        for line in (r.stdout or "").splitlines():
            if KERNEL_KEEP.search(line):
                log_event(f"HISTORICAL[{label}]  {line}")


def watch_kernel() -> None:
    """Follow the kernel log and record noteworthy GPU/PCIe lines live."""
    while True:
        try:
            proc = subprocess.Popen(
                ["journalctl", "-k", "-f", "-n", "0", "-o", "short-iso"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            assert proc.stdout is not None
            for line in proc.stdout:
                if KERNEL_KEEP.search(line):
                    log_event("KERNEL  " + line.strip())
        except Exception as exc:  # noqa: BLE001 - keep the watcher alive
            log_event(f"WATCHER-ERROR journalctl: {exc}")
        time.sleep(3)


def sample_status() -> None:
    header = "timestamp,index,pci,util_pct,mem_used_mib,mem_total_mib,temp_c," \
             "power_w,pstate,pcie_gen,pcie_width,throttle_hex,ecc_uncorr\n"
    if not os.path.exists(STATUS) or os.path.getsize(STATUS) == 0:
        with open(STATUS, "a") as f:
            f.write(header)
    while True:
        try:
            r = subprocess.run(
                ["nvidia-smi", f"--query-gpu={STATUS_FIELDS}",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15)
            ts = now()
            if r.stderr and "device handle" in r.stderr:
                for line in r.stderr.splitlines():
                    if line.strip():
                        log_event("SMI-ERROR  " + line.strip())
            _rotate(STATUS)
            with open(STATUS, "a") as f:
                for line in (r.stdout or "").strip().splitlines():
                    if line.strip():
                        f.write(f"{ts}, {line}\n")
                f.flush()
        except Exception as exc:  # noqa: BLE001
            log_event(f"SAMPLER-ERROR {exc}")
        time.sleep(SAMPLE_SECONDS)


def main() -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    log_event("=== gpu-health-logger started ===")
    seed_from_journal()
    threading.Thread(target=sample_status, daemon=True).start()
    watch_kernel()


if __name__ == "__main__":
    main()
