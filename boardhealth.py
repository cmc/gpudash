"""Board and bus health for the dashboard: fans, slot and DIMM temperatures from
IPMI, GPU throttle reasons, PCIe AER error counts and NVIDIA Xid events.

IPMI and the kernel log both need root on a typical box, and ``ipmitool sdr``
takes a couple of seconds, so ``BoardPoller`` reads them on a background thread
every ``POLL_SECONDS`` through ``sudo -n``. A box without ipmitool, without a
BMC or without passwordless sudo gets an empty snapshot and the dashboard hides
what it cannot show.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from typing import Optional

POLL_SECONDS = 10.0
# Searching this boot's kernel log costs about two seconds of CPU on a busy box.
XID_POLL_SECONDS = 60.0
COMMAND_TIMEOUT = 15.0

# --------------------------------------------------------------------------- #
# IPMI sensor data records
# --------------------------------------------------------------------------- #

_SDR_RE = re.compile(r"^\s*([^|]+?)\s*\|\s*(-?\d+(?:\.\d+)?)\s+(RPM|degrees C)\s*\|\s*(\w+)")


def parse_sdr(text: Optional[str]) -> dict:
    """Fans in RPM, PCIe slot and DIMM temperatures in °C from ``ipmitool sdr``.

    Sensors that are disabled or have no reading are left out; a fan that
    reads 0 RPM is kept, because a stopped fan is what the panel is for.
    """
    board: dict = {"fans": [], "slots": [], "dimms": []}
    for line in (text or "").splitlines():
        match = _SDR_RE.match(line)
        if not match or match.group(4) == "ns":
            continue
        name, value, unit = match.group(1), float(match.group(2)), match.group(3)
        if unit == "RPM":
            board["fans"].append((name, int(value)))
        elif name.upper().startswith("PCIE"):
            board["slots"].append((name.removesuffix(" Temp"), value))
        elif name.upper().startswith("DIMM"):
            board["dimms"].append((name.removesuffix("_Temp"), value))
    return board


# --------------------------------------------------------------------------- #
# GPU clock throttle reasons (nvidia-smi clocks_event_reasons.active bitmask)
# --------------------------------------------------------------------------- #

# Bit 0x1 (GPU idle) and 0x2 (application clock setting) are left out: they
# are normal and would make every idle card look throttled.
_THROTTLE_BITS = (
    (0x4, "pwr cap"),
    (0x8, "HW slow"),
    (0x10, "sync boost"),
    (0x20, "SW therm"),
    (0x40, "HW therm"),
    (0x80, "pwr brake"),
)
_SERIOUS = {"HW slow", "SW therm", "HW therm", "pwr brake"}


def throttle_reasons(mask: Optional[str]) -> Optional[list]:
    """Names of the active throttle reasons, ``[]`` for none, None if unreadable."""
    try:
        value = int(str(mask).strip(), 16)
    except (TypeError, ValueError):
        return None
    return [name for bit, name in _THROTTLE_BITS if value & bit]


def throttle_is_serious(reasons: list) -> bool:
    """Heat or hardware throttling, as opposed to running into the power limit."""
    return any(r in _SERIOUS for r in reasons)


# --------------------------------------------------------------------------- #
# PCIe Advanced Error Reporting counters
# --------------------------------------------------------------------------- #

def sysfs_bdf(bus_id: Optional[str]) -> Optional[str]:
    """``00000000:01:00.0`` (nvidia-smi) -> ``0000:01:00.0`` (sysfs)."""
    if not bus_id:
        return None
    domain, _, rest = bus_id.strip().lower().partition(":")
    if not rest:
        return None
    return f"{domain[-4:]}:{rest}"


def aer_counts(bdf: Optional[str], root: str = "/sys/bus/pci/devices") -> Optional[dict]:
    """Errors since boot as ``{"corr", "nonfatal", "fatal"}``, None if unreadable."""
    if not bdf:
        return None
    counts = {}
    for key, name, total in (("corr", "aer_dev_correctable", "TOTAL_ERR_COR"),
                             ("nonfatal", "aer_dev_nonfatal", "TOTAL_ERR_NONFATAL"),
                             ("fatal", "aer_dev_fatal", "TOTAL_ERR_FATAL")):
        try:
            with open(os.path.join(root, bdf, name), encoding="utf-8") as fh:
                for line in fh:
                    label, _, value = line.strip().rpartition(" ")
                    if label == total:
                        counts[key] = int(value)
        except (OSError, ValueError):
            return None
    return counts if len(counts) == 3 else None


# --------------------------------------------------------------------------- #
# Xid events in the kernel log
# --------------------------------------------------------------------------- #

def count_xids(log: str) -> int:
    return sum(1 for line in log.splitlines() if "NVRM: Xid" in line)


# --------------------------------------------------------------------------- #
# Background poller
# --------------------------------------------------------------------------- #

def _run_privileged(cmd: list, run=subprocess.run, ok_codes=(0,)) -> Optional[str]:
    """Run as is when root, otherwise through ``sudo -n``; None on any failure."""
    if os.geteuid() != 0:
        cmd = ["sudo", "-n"] + cmd
    try:
        result = run(cmd, capture_output=True, text=True, timeout=COMMAND_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    return (result.stdout or "") if result.returncode in ok_codes else None


def _read_sdr(run=subprocess.run) -> Optional[str]:
    return _run_privileged(["ipmitool", "sdr"], run=run)


_KERNEL_LOG = ["journalctl", "-k", "-b", "--no-pager", "-o", "cat"]


def _kernel_log_visible(run=subprocess.run) -> bool:
    """True when this user can read the kernel journal without sudo.

    Members of ``adm`` or ``systemd-journal`` can. Everyone else gets an empty
    result with no error, which is indistinguishable from "no Xid events", so
    ask for one line that is always there before trusting an unprivileged read.
    """
    try:
        result = run(_KERNEL_LOG + ["-n", "1"], capture_output=True, text=True,
                     timeout=COMMAND_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and bool((result.stdout or "").strip())


def _read_kernel_log(run=subprocess.run) -> Optional[str]:
    # journalctl --grep exits 1 when no line matches: zero Xid events.
    cmd = _KERNEL_LOG + ["--grep", "NVRM: Xid"]
    if os.geteuid() != 0 and _kernel_log_visible(run):
        # No sudo needed, and sudo rules cannot express this command anyway on
        # sudo-rs, which will not match an argument containing a space.
        try:
            result = run(cmd, capture_output=True, text=True, timeout=COMMAND_TIMEOUT)
        except (OSError, subprocess.SubprocessError):
            return None
        return (result.stdout or "") if result.returncode in (0, 1) else None
    return _run_privileged(cmd, run=run, ok_codes=(0, 1))


class BoardPoller:
    def __init__(self, read_sdr=_read_sdr, read_kernel_log=_read_kernel_log) -> None:
        self._read_sdr = read_sdr
        self._read_kernel_log = read_kernel_log
        self._lock = threading.Lock()
        self._snapshot: dict = {**parse_sdr(None), "xids": None}
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def refresh(self, xids: bool = True) -> None:
        """Re-read the sensors, and the Xid count too unless ``xids`` is False."""
        snapshot = parse_sdr(None)
        try:
            snapshot = parse_sdr(self._read_sdr())
        except Exception:  # noqa: BLE001 - a broken BMC must not stop the dashboard
            pass
        with self._lock:
            count = self._snapshot["xids"]
        if xids:
            count = None
            try:
                log = self._read_kernel_log()
                count = count_xids(log) if log is not None else None
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            self._snapshot = {**snapshot, "xids": count}

    def snapshot(self) -> dict:
        with self._lock:
            return {k: list(v) if isinstance(v, list) else v
                    for k, v in self._snapshot.items()}

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="boardhealth", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        next_xid = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            self.refresh(xids=now >= next_xid)
            if now >= next_xid:
                next_xid = now + XID_POLL_SECONDS
            self._stop.wait(POLL_SECONDS)
