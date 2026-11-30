#!/usr/bin/env python3
"""gpudash - a full-screen console dashboard for the GPU workstation.

Renders a live, auto-refreshing view of the NVIDIA GPUs (the star of the show),
CPU cores, memory, disks and network using the `rich` library. Designed to sit on
the physical console so system state is visible at a glance.

Quit with `q` or Ctrl-C.
"""

from __future__ import annotations

import argparse
import glob
import io
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Optional

import psutil
from rich.align import Align
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import boardhealth
import gpujobs

REFRESH_SECONDS = 1.0
NVIDIA_SMI_TIMEOUT = 2.0

# --------------------------------------------------------------------------- #
# Small formatting helpers
# --------------------------------------------------------------------------- #

def _to_float(value: str) -> Optional[float]:
    """Parse a numeric nvidia-smi field, tolerating 'N/A' / '[N/A]'."""
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _to_int(value: str) -> Optional[int]:
    f = _to_float(value)
    return int(f) if f is not None else None


def pct_color(pct: float, warn: float = 70.0, crit: float = 90.0) -> str:
    if pct >= crit:
        return "bold red"
    if pct >= warn:
        return "yellow"
    return "green"


def temp_color(temp: Optional[float]) -> str:
    if temp is None:
        return "grey58"
    if temp >= 85:
        return "bold red"
    if temp >= 70:
        return "yellow"
    return "green"


def make_bar(pct: Optional[float], width: int = 24, warn: float = 70.0, crit: float = 90.0) -> Text:
    """A coloured unicode progress bar."""
    if pct is None:
        return Text("─" * width, style="grey37")
    pct = max(0.0, min(100.0, float(pct)))
    filled = int(round(width * pct / 100.0))
    filled = min(filled, width)
    bar = Text()
    bar.append("█" * filled, style=pct_color(pct, warn, crit))
    bar.append("░" * (width - filled), style="grey37")
    return bar


class Gauge:
    """A coloured bar that expands to fill the available column width."""

    def __init__(self, pct: Optional[float], warn: float = 70.0, crit: float = 90.0,
                 min_width: int = 8):
        self.pct = None if pct is None else max(0.0, min(100.0, float(pct)))
        self.warn = warn
        self.crit = crit
        self.min_width = min_width

    def __rich_measure__(self, console, options):
        from rich.measure import Measurement
        return Measurement(self.min_width, options.max_width)

    def __rich_console__(self, console, options):
        width = max(1, options.max_width)
        if self.pct is None:
            yield Text("─" * width, style="grey37")
            return
        filled = min(width, int(round(width * self.pct / 100.0)))
        bar = Text()
        bar.append("█" * filled, style=pct_color(self.pct, self.warn, self.crit))
        bar.append("░" * (width - filled), style="grey37")
        yield bar


class Spark:
    """A per-sample coloured sparkline that expands to fill the column width.

    Shows the most recent ``width`` samples; each column is coloured by its own
    value so spikes stand out even at a glance.
    """

    BLOCKS = "▁▂▃▄▅▆▇█"

    def __init__(self, values, warn: float = 70.0, crit: float = 90.0):
        self.values = values
        self.warn = warn
        self.crit = crit

    def __rich_measure__(self, console, options):
        from rich.measure import Measurement
        return Measurement(8, options.max_width)

    def __rich_console__(self, console, options):
        width = max(1, options.max_width)
        vals = list(self.values)[-width:]
        out = Text()
        pad = width - len(vals)
        if pad > 0:
            out.append("·" * pad, style="grey30")
        levels = len(self.BLOCKS) - 1
        for v in vals:
            v = max(0.0, min(100.0, float(v)))
            out.append(self.BLOCKS[int(round(v / 100.0 * levels))],
                       style=pct_color(v, self.warn, self.crit))
        yield out


def human_bytes(num: float, suffix: str = "B") -> str:
    for unit in ("", "K", "M", "G", "T", "P"):
        if abs(num) < 1024.0:
            return f"{num:5.1f}{unit}{suffix}"
        num /= 1024.0
    return f"{num:.1f}E{suffix}"


def human_rate(bytes_per_sec: float) -> str:
    return human_bytes(bytes_per_sec) + "/s"


# --------------------------------------------------------------------------- #
# GPU
# --------------------------------------------------------------------------- #

def short_gpu_name(name: str) -> str:
    """"NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition" ->
    "RTX PRO 6000 Blackwell Max-Q", so the card title is not cut off."""
    name = name.removeprefix("NVIDIA ")
    return name.removesuffix(" Workstation Edition").removesuffix(" Server Edition")


def total_gpu_power(gpus: list) -> Optional[tuple]:
    """(draw, limit) in watts summed over the cards that report a draw."""
    reporting = [g for g in gpus if g.get("power") is not None]
    if not reporting:
        return None
    return (sum(g["power"] for g in reporting),
            sum(g.get("power_limit") or 0.0 for g in reporting))


class GPUMonitor:
    """Collects NVIDIA GPU stats via nvidia-smi.

    ``get_gpu_info`` returns a list of per-GPU dicts, or ``None`` when no GPUs
    are present / nvidia-smi is unavailable. Memory values are in MiB (as
    reported by nvidia-smi with --nounits).
    """

    # Order matters: the first seven fields are the core, always-present set and
    # are relied on by the test-suite. Extra fields are only appended, never
    # reordered, so older/shorter output still parses correctly.
    QUERY_FIELDS_BASE = (
        "index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,"
        "power.draw,power.limit,fan.speed,clocks.sm,utilization.memory,"
        "clocks.mem,pstate,pcie.link.gen.current,pcie.link.width.current,"
        "pcie.link.gen.max,pcie.link.width.max,uuid"
    )
    # Drivers older than 535 call the throttle mask clocks_throttle_reasons and
    # reject the whole query over one unknown field, so get_gpu_info falls back
    # to the base set when this one fails.
    QUERY_FIELDS = QUERY_FIELDS_BASE + ",pci.bus_id,clocks_event_reasons.active"

    # Per-GPU rolling history of util% and VRAM% for the sparkline trends.
    _history: dict = {}
    HISTORY_MAX = 400
    last_gpus: list = []

    @staticmethod
    def get_gpu_info() -> Optional[list[dict]]:
        result = None
        for fields in (GPUMonitor.QUERY_FIELDS, GPUMonitor.QUERY_FIELDS_BASE):
            try:
                result = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={fields}",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT,
                )
            except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
                return None
            if result.returncode == 0:
                break

        if result is None or result.returncode != 0:
            return None

        output = (result.stdout or "").strip()
        if not output:
            return None

        gpus: list[dict] = []
        for line in output.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                continue
            gpu = {
                "index": parts[0],
                "name": parts[1],
                "memory_used": _to_int(parts[2]) or 0,
                "memory_total": _to_int(parts[3]) or 0,
                "utilization": _to_int(parts[4]) or 0,
                "temperature": _to_int(parts[5]) or 0,
                "power": _to_float(parts[6]),
            }
            if len(parts) >= 8:
                gpu["power_limit"] = _to_float(parts[7])
            if len(parts) >= 9:
                gpu["fan"] = _to_int(parts[8])
            if len(parts) >= 10:
                gpu["clock_sm"] = _to_int(parts[9])
            if len(parts) >= 11:
                gpu["mem_util"] = _to_int(parts[10])
            if len(parts) >= 12:
                gpu["clock_mem"] = _to_int(parts[11])
            if len(parts) >= 13:
                gpu["pstate"] = parts[12]
            if len(parts) >= 14:
                gpu["pcie_gen"] = _to_int(parts[13])
            if len(parts) >= 15:
                gpu["pcie_width"] = _to_int(parts[14])
            if len(parts) >= 16:
                gpu["pcie_gen_max"] = _to_int(parts[15])
            if len(parts) >= 17:
                gpu["pcie_width_max"] = _to_int(parts[16])
            if len(parts) >= 18:
                gpu["uuid"] = parts[17]
            if len(parts) >= 19:
                gpu["bus_id"] = parts[18]
                gpu["aer"] = boardhealth.aer_counts(boardhealth.sysfs_bdf(parts[18]))
            if len(parts) >= 20:
                gpu["throttle"] = boardhealth.throttle_reasons(parts[19])
            gpus.append(gpu)

        return gpus or None

    # Matches nvidia-smi's stderr complaint about a GPU it can no longer reach,
    # e.g. "Unable to determine the device handle for GPU0: 0000:01:00.0: Unknown Error".
    _FAIL_RE = re.compile(
        r"Unable to determine the device handle for GPU\s*(\d+):\s*([0-9A-Fa-f:.]+):\s*(.+)")

    @staticmethod
    def get_failed_gpus() -> list:
        """GPUs the driver enumerates but nvidia-smi can no longer talk to.

        These never appear in the normal --query-gpu stdout, so we parse the
        error lines nvidia-smi writes to stderr and surface them explicitly.
        """
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return []
        stderr = result.stderr if isinstance(getattr(result, "stderr", None), str) else ""
        failed = []
        for m in GPUMonitor._FAIL_RE.finditer(stderr):
            failed.append({
                "index": m.group(1),
                "pci": m.group(2),
                "reason": m.group(3).strip(),
            })
        return failed

    @staticmethod
    def get_compute_apps() -> dict:
        """Map GPU uuid -> list of {pid, name, mem} for processes using the GPU."""
        try:
            result = subprocess.run(
                ["nvidia-smi",
                 "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return {}
        if result.returncode != 0:
            return {}

        apps: dict = {}
        for line in (result.stdout or "").strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            uuid = parts[0]
            pid = _to_int(parts[1])
            mem = _to_int(parts[3])
            if pid is None or mem is None:
                continue
            name = os.path.basename(parts[2]) or parts[2]
            apps.setdefault(uuid, []).append({"pid": pid, "name": name, "mem": mem})
        for procs in apps.values():
            procs.sort(key=lambda p: p["mem"], reverse=True)
        return apps

    @staticmethod
    def render(labels: Optional[dict] = None) -> Panel:
        gpus = GPUMonitor.get_gpu_info() or []
        GPUMonitor.last_gpus = gpus  # the header sums their power
        failed = GPUMonitor.get_failed_gpus()

        if not gpus and not failed:
            body: object = Align.center(
                Text("no NVIDIA GPUs detected (nvidia-smi unavailable)", style="yellow"),
                vertical="middle",
            )
            return Panel(body, title="[bold red]GPU[/bold red]", border_style="red")

        apps = GPUMonitor.get_compute_apps()

        # Merge healthy + failed GPUs, ordered by index, so a fault shows up in
        # place rather than the card silently disappearing.
        def _idx(item):
            try:
                return int(item[1]["index"])
            except (KeyError, ValueError, TypeError):
                return 999
        entries = [("ok", g) for g in gpus] + [("err", f) for f in failed]
        entries.sort(key=_idx)

        # Wrap cards into a grid so each card stays wide and readable. With many
        # GPUs a single row gets cramped, so cap columns per row (e.g. 4 GPUs
        # render as a 2x2 grid rather than 1x4).
        n = len(entries)
        per_row = 1 if n == 1 else 2 if n <= 4 else 3 if n <= 9 else 4
        # Multi-GPU boxes are stacked in rows, so use a compact card to keep all
        # of them (and their processes) fully on screen.
        compact = n > 2
        cards = [
            GPUMonitor._render_card(item, apps, compact=compact, labels=labels)
            if kind == "ok"
            else GPUMonitor._render_error_card(item, compact=compact)
            for kind, item in entries
        ]

        grid = Table.grid(expand=True, padding=(0 if compact else 1, 2))
        for _ in range(per_row):
            grid.add_column(ratio=1)
        for i in range(0, len(cards), per_row):
            row = cards[i:i + per_row]
            row += [""] * (per_row - len(row))  # pad short final row
            grid.add_row(*row)

        border = "red" if failed else "bright_cyan"
        title = ("[bold white on dark_red]  NVIDIA COMPUTE  [/bold white on dark_red]"
                 if not failed else
                 f"[bold white on red]  NVIDIA COMPUTE — {len(failed)} GPU FAULT  [/bold white on red]")
        return Panel(
            Align(grid, vertical="middle", width=None),
            title=title, border_style=border, padding=(1, 2),
        )

    @staticmethod
    def _render_error_card(err: dict, compact: bool = False) -> Panel:
        idx = err.get("index", "?")
        pci = err.get("pci", "?")
        reason = err.get("reason", "unknown error")

        body = Text()
        body.append("⚠  DEVICE ERROR\n\n", style="bold red")
        body.append("nvidia-smi cannot access this GPU\n", style="yellow")
        body.append(f"PCI {pci}\n", style="grey85")
        body.append(reason + "\n\n", style="grey70")
        body.append("recovery: reboot the node", style="bold red")

        title = Text()
        title.append(f" {idx} ", style="bold white on red")
        title.append("  GPU FAULT", style="bold red")
        padding = (0, 2) if compact else (1, 2)
        return Panel(Align.center(body, vertical="middle"), title=title,
                     title_align="left", border_style="red", padding=padding)

    @staticmethod
    def _health_line(gpu: dict) -> Optional[Text]:
        """Throttle reason and PCIe errors (correctable/non-fatal/fatal since boot),
        when the driver and sysfs report them."""
        reasons = gpu.get("throttle")
        aer = gpu.get("aer")
        if reasons is None and aer is None:
            return None
        line = Text()
        if reasons is not None:
            line.append("Throttle ", style="grey62")
            if not reasons:
                line.append("none", style="green")
            else:
                serious = boardhealth.throttle_is_serious(reasons)
                line.append(" ".join(reasons), style="bold red" if serious else "yellow")
            line.append("    ")
        if aer is not None:
            style = ("bold red" if aer["fatal"] or aer["nonfatal"]
                     else "yellow" if aer["corr"] else "green")
            line.append("PCIe err ", style="grey62")
            line.append(f"{aer['corr']}/{aer['nonfatal']}/{aer['fatal']}", style=style)
        return line

    @staticmethod
    def _render_card(gpu: dict, apps: dict, compact: bool = False,
                     labels: Optional[dict] = None) -> Panel:
        used = gpu["memory_used"] / 1024.0   # MiB -> GiB
        total = gpu["memory_total"] / 1024.0
        mem_pct = (used / total * 100.0) if total else 0.0
        util = float(gpu["utilization"])
        temp = gpu.get("temperature")
        power = gpu.get("power")
        power_limit = gpu.get("power_limit")
        p_pct = (power / power_limit * 100.0) if (power and power_limit) else 0.0

        # Record rolling history for the trend sparklines.
        key = gpu.get("uuid") or gpu["index"]
        hist = GPUMonitor._history.setdefault(key, {"util": [], "mem": []})
        hist["util"].append(util)
        hist["mem"].append(mem_pct)
        for series in hist.values():
            if len(series) > GPUMonitor.HISTORY_MAX:
                del series[:-GPUMonitor.HISTORY_MAX]

        # Full-width, stretching gauges.
        bars = Table.grid(expand=True, padding=(0, 1))
        bars.add_column(justify="right", width=5, style="bold grey85", no_wrap=True)
        bars.add_column(ratio=1)
        bars.add_column(justify="right", width=17, no_wrap=True)

        bars.add_row("GPU", Gauge(util),
                     Text(f"{util:4.0f} %", style="bold " + pct_color(util)))
        bars.add_row("", Spark(hist["util"]), Text(""))
        bars.add_row("VRAM", Gauge(mem_pct),
                     Text(f"{used:5.1f}/{total:4.0f} GB", style="bold " + pct_color(mem_pct)))
        if not compact:
            bars.add_row("", Spark(hist["mem"]), Text(""))
        if power is not None:
            plim = f"/{power_limit:.0f}" if power_limit else ""
            bars.add_row("PWR", Gauge(p_pct, warn=80, crit=95),
                         Text(f"{power:4.0f}{plim} W", style="bold " + pct_color(p_pct, 80, 95)))

        # Stats grid (labelled key/value pairs, four per line, spread out).
        stats = Table.grid(expand=True, padding=(0, 1))
        for _ in range(4):
            stats.add_column(ratio=1, no_wrap=True)

        def kv(label: str, value: str, style: str = "white") -> Text:
            t = Text()
            t.append(f"{label} ", style="grey62")
            t.append(value, style=style)
            return t

        temp_txt = f"{temp}°C" if temp is not None else "--"
        fan = gpu.get("fan")
        fan_txt = f"{fan}%" if fan is not None else "n/a"
        membw = gpu.get("mem_util")
        membw_txt = f"{membw}%" if membw is not None else "--"

        # PCIe: show current/max so an idle GPU that has downshifted its link
        # (e.g. Blackwell dropping to gen1 x8 at P8 to save power) is obvious.
        gc, gm = gpu.get("pcie_gen"), gpu.get("pcie_gen_max")
        wc, wm = gpu.get("pcie_width"), gpu.get("pcie_width_max")
        pcie = "--"
        if gc:
            g = f"gen{gc}/{gm}" if gm and gm != gc else f"gen{gc}"
            w = ""
            if wc:
                w = f" x{wc}/{wm}" if wm and wm != wc else f" x{wc}"
            pcie = g + w

        stats.add_row(
            kv("Temp", temp_txt, temp_color(temp)),
            kv("Fan", fan_txt),
            kv("MemBW", membw_txt, pct_color(float(membw)) if membw is not None else "grey58"),
            kv("State", gpu.get("pstate", "--"), "magenta"),
        )
        stats.add_row(
            kv("SM clk", f"{gpu['clock_sm']}MHz" if gpu.get("clock_sm") else "--", "cyan"),
            kv("Mem clk", f"{gpu['clock_mem']}MHz" if gpu.get("clock_mem") else "--", "cyan"),
            kv("Free", f"{total - used:.1f}GB", "green"),
            kv("PCIe", pcie, "grey78"),
        )
        health = GPUMonitor._health_line(gpu)

        # Top processes using this GPU.
        procs = apps.get(gpu.get("uuid", ""), [])
        max_procs = 2 if compact else 5
        proc_tab = Table.grid(expand=True, padding=(0, 1))
        proc_tab.add_column(justify="right", style="grey62", no_wrap=True, width=8)   # pid
        proc_tab.add_column(style="white", ratio=1, no_wrap=True)                     # name
        proc_tab.add_column(justify="right", style="bold yellow", no_wrap=True, width=9)  # mem
        if not compact:
            proc_tab.add_row(Text("PID", style="bold grey58"),
                             Text("PROCESS", style="bold grey58"),
                             Text("VRAM", style="bold grey58"))
        if procs:
            for p in procs[:max_procs]:
                # Name the model when the process belongs to a known job.
                model = (labels or {}).get(p["pid"])
                name = Text(model, style="bold bright_cyan") if model else p["name"][:28]
                proc_tab.add_row(str(p["pid"]), name, f"{p['mem']/1024:.1f}G")
        else:
            proc_tab.add_row("", Text("idle — no compute processes", style="grey50"), "")

        title = Text()
        title.append(f" {gpu['index']} ", style="bold black on bright_cyan")
        title.append(f"  {short_gpu_name(gpu['name'])}", style="bold white")

        health_lines = [health] if health is not None else []
        if compact:
            body = Group(bars, stats, *health_lines, proc_tab)
            padding = (0, 2)
        else:
            body = Group(bars, Text(""), stats, *health_lines, Text(""), proc_tab)
            padding = (1, 2)
        return Panel(body, title=title, title_align="left",
                     border_style="bright_blue", padding=padding)


# --------------------------------------------------------------------------- #
# Jobs: one row per model / process holding GPUs
# --------------------------------------------------------------------------- #

DASH = "—"


def fmt_reqs(stats: dict) -> str:
    """Requests in flight: "3 +1 q" (vLLM) or "2 / 4" busy slots (llama.cpp)."""
    running = stats.get("running")
    if running is None:
        return DASH
    out = f"{running} / {stats['slots']}" if stats.get("slots") else str(running)
    if stats.get("waiting"):
        out += f" +{stats['waiting']} q"
    return out


def fmt_rate(value: Optional[float]) -> str:
    if value is None:
        return DASH
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    if value >= 10 or value == 0:
        return f"{value:.0f}"
    return f"{value:.1f}"


def jobs_panel_height(rows: list) -> int:
    """Lines the Jobs panel needs: borders, header and one line per job."""
    return len(rows) + 3 if rows else 0


def render_jobs(rows: list, now: Optional[float] = None) -> Optional[Panel]:
    """The Jobs panel, or None when nothing is holding a GPU.

    ``rows`` is ``JobTracker.snapshot()``: ``[(Job, stats, out-tok/s history)]``.
    """
    if not rows:
        return None
    now = time.time() if now is None else now

    table = Table.grid(expand=True, padding=(0, 2))
    table.add_column(ratio=3, no_wrap=True, overflow="ellipsis")    # model
    table.add_column(no_wrap=True)                                  # engine
    table.add_column(ratio=2, no_wrap=True, overflow="ellipsis")    # owner
    table.add_column(no_wrap=True)                                  # gpus
    table.add_column(justify="right", no_wrap=True)                 # uptime
    table.add_column(justify="right", no_wrap=True)                 # reqs
    table.add_column(justify="right", no_wrap=True)                 # in tok/s
    table.add_column(justify="right", no_wrap=True)                 # out tok/s
    table.add_column(width=16, no_wrap=True)                        # trend
    table.add_column(justify="right", no_wrap=True)                 # ttft
    table.add_column(justify="right", no_wrap=True)                 # kv
    table.add_column(justify="right", no_wrap=True)                 # errors

    head = "bold grey58"
    table.add_row(*(Text(h, style=head) for h in (
        "MODEL", "ENGINE", "OWNER", "GPUS", "UP", "REQS", "IN tok/s", "OUT tok/s",
        "TREND", "TTFT", "KV", "ERR")))

    for job, stats, history in rows:
        uptime = gpujobs.format_uptime(now - job.started if job.started else None)
        cells = [
            Text(job.model, style="bold bright_cyan"),
            Text(job.engine, style="white" if job.engine != "process" else "grey58"),
            Text(job.owner or DASH, style="grey70"),
            Text(gpujobs.format_gpus(job.gpus), style="bold white"),
            Text(uptime, style="grey70"),
        ]
        if job.port is None:
            # An ordinary process: there is no serving endpoint to ask.
            cells += [Text("")] * 7
        elif not stats.get("available"):
            cells += [Text("no stats", style="yellow")] + [Text("")] * 6
        else:
            running = stats.get("running") or 0
            ttft = stats.get("ttft")
            kv = stats.get("kv_pct")
            errors = stats.get("errors")
            max_tps = max(history) if history else 0.0
            trend = Spark([v / max_tps * 100.0 if max_tps else 0.0 for v in history],
                          warn=101.0, crit=101.0)
            cells += [
                Text(fmt_reqs(stats), style="bold green" if running else "grey58"),
                Text(fmt_rate(stats.get("in_tps")), style="cyan"),
                Text(fmt_rate(stats.get("out_tps")), style="bold green"),
                trend,
                Text(f"{ttft:.2f}s" if ttft is not None else DASH, style="white"),
                Text(f"{kv:.0f}%" if kv is not None else DASH,
                     style=pct_color(kv) if kv is not None else "grey58"),
                Text(str(errors) if errors is not None else DASH,
                     style="bold red" if errors else "grey58"),
            ]
        table.add_row(*cells)

    return Panel(table, title="[bold cyan]Jobs[/bold cyan]", title_align="left",
                 border_style="cyan", padding=(0, 1))


# --------------------------------------------------------------------------- #
# CPU
# --------------------------------------------------------------------------- #

CPU_TEMP_WARN = 80.0
CPU_TEMP_CRIT = 90.0
CPU_TEMP_HISTORY = 24


def cpu_temp_color(temp: float) -> str:
    if temp >= CPU_TEMP_CRIT:
        return "bold red"
    if temp >= CPU_TEMP_WARN:
        return "yellow"
    return "green"


def _plausible(temp) -> bool:
    return temp is not None and 0.0 < temp < 150.0


def pick_cpu_temp(sensors: dict) -> Optional[float]:
    """The CPU temperature from ``psutil.sensors_temperatures()`` output.

    AMD reports one control temperature (Tctl); Intel reports one per package.
    Some boards only expose it through their embedded controller.
    """
    def readings(chip, *labels):
        return [r.current for r in sensors.get(chip, [])
                if _plausible(r.current)
                and (not labels or any((r.label or "").startswith(l) for l in labels))]

    for chip, labels in (("k10temp", ("Tctl",)), ("k10temp", ("Tdie",)),
                         ("zenpower", ("Tdie", "Tctl")), ("coretemp", ("Package",)),
                         ("cpu_thermal", ())):
        found = readings(chip, *labels)
        if found:
            return max(found)
    board = [r.current for rows in sensors.values() for r in rows
             if _plausible(r.current) and (r.label or "").upper().startswith("CPU")]
    return max(board) if board else None


def pick_vrm_temps(sensors: dict) -> list:
    return [r.current for rows in sensors.values() for r in rows
            if _plausible(r.current) and (r.label or "").upper().startswith("VRM")]


def _read_sensors() -> dict:
    reader = getattr(psutil, "sensors_temperatures", None)  # absent on macOS
    return reader() if reader else {}


class CPUMonitor:
    def __init__(self, read_sensors=_read_sensors) -> None:
        self._read_sensors = read_sensors
        self._temp_history: list = []
        self.model = self._read_model()
        physical = psutil.cpu_count(logical=False) or 0
        logical = psutil.cpu_count(logical=True) or 0
        self.topology = f"{physical}C/{logical}T" if physical and logical else ""
        # Prime the per-core counters so the first frame shows a real delta.
        psutil.cpu_percent(percpu=True)

    @staticmethod
    def _read_model() -> str:
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
        return "CPU"

    def render(self) -> Panel:
        per_core = psutil.cpu_percent(percpu=True)
        overall = sum(per_core) / len(per_core) if per_core else 0.0
        try:
            load1, load5, load15 = os.getloadavg()
        except (OSError, AttributeError):
            load1 = load5 = load15 = 0.0

        header = Text()
        header.append_text(make_bar(overall, width=30))
        header.append(f"  {overall:5.1f}%", style=pct_color(overall))
        header.append(f"   load {load1:.2f} {load5:.2f} {load15:.2f}",
                      style="grey70")
        header.append_text(self._temperature_text())

        n = len(per_core)
        if n > 32:
            core_view = self._heatmap(per_core)
        else:
            core_view = self._core_bars(per_core)

        topo = f" [grey62]· {self.topology}[/grey62]" if self.topology else ""
        body = Group(header, Text(""), core_view)
        return Panel(
            body,
            title=f"[bold cyan]CPU[/bold cyan] [grey58]{self.model}[/grey58]{topo}",
            title_align="left", border_style="cyan", padding=(0, 1),
        )

    def _temperature_text(self) -> Text:
        """"   55°C ▂▃▃▄   VRM 39° 41°", or nothing when no sensor answers."""
        out = Text()
        try:
            sensors = self._read_sensors() or {}
        except Exception:  # noqa: BLE001 - a flaky sensor must not break the panel
            return out
        temp = pick_cpu_temp(sensors)
        if temp is None:
            return out
        self._temp_history.append(temp)
        del self._temp_history[:-CPU_TEMP_HISTORY]
        out.append(f"   {temp:.0f}°C ", style="bold " + cpu_temp_color(temp))
        # Trend over a fixed 30-100 °C scale, so the height means the same thing
        # from one minute to the next.
        blocks = Spark.BLOCKS
        for value in self._temp_history:
            level = max(0.0, min(1.0, (value - 30.0) / 70.0))
            out.append(blocks[int(round(level * (len(blocks) - 1)))],
                       style=cpu_temp_color(value))
        vrms = pick_vrm_temps(sensors)
        if vrms:
            out.append("   VRM " + " ".join(f"{v:.0f}°" for v in vrms),
                       style=cpu_temp_color(max(vrms)))
        return out

    @staticmethod
    def _core_bars(per_core) -> Table:
        """Labelled per-core bars, for machines with a modest core count."""
        n = len(per_core)
        cols = 4 if n >= 16 else 2 if n >= 4 else 1
        rows = (n + cols - 1) // cols

        grid = Table.grid(expand=True, padding=(0, 2))
        for _ in range(cols):
            grid.add_column(ratio=1)

        cells = []
        for i, val in enumerate(per_core):
            cell = Text()
            cell.append(f"{i:>2} ", style="grey58")
            cell.append_text(make_bar(val, width=10))
            cell.append(f" {val:3.0f}%", style=pct_color(val))
            cells.append(cell)
        while len(cells) < rows * cols:
            cells.append(None)

        for r in range(rows):
            row_cells = []
            for c in range(cols):
                idx = c * rows + r
                row_cells.append(cells[idx] if idx < len(cells) and cells[idx] else Text(""))
            grid.add_row(*row_cells)
        return grid

    @staticmethod
    def _heatmap(per_core, per_row: int = 32) -> Group:
        """Compact one-glyph-per-thread heatmap for high-core-count machines.

        Each thread is a block whose height and colour encode its load, so the
        overall busy/idle pattern of dozens of threads is readable at a glance.
        One ``Text`` per row: rich's SVG export keeps embedded newlines on a
        single baseline, which would stack the rows on top of each other.
        """
        blocks = Spark.BLOCKS  # "▁▂▃▄▅▆▇█"
        levels = len(blocks) - 1
        lines: list[Text] = []
        line = Text()
        for i, val in enumerate(per_core):
            if i and i % per_row == 0:
                lines.append(line)
                line = Text()
            elif i and i % 8 == 0:
                line.append(" ")
            v = max(0.0, min(100.0, float(val)))
            glyph = blocks[int(round(v / 100.0 * levels))]
            if v < 5:
                style = "grey35"
            elif v < 50:
                style = "green"
            elif v < 80:
                style = "yellow"
            else:
                style = "bold red"
            line.append(glyph, style=style)
        if line.cell_len:
            lines.append(line)
        return Group(*lines)


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #

class MemoryMonitor:
    @staticmethod
    def render(dimms: Optional[list] = None) -> Panel:
        mem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        gib = 1024 ** 3

        t = Table.grid(padding=(0, 1))
        t.add_column(justify="right", style="grey70", no_wrap=True)
        t.add_column(no_wrap=True)

        ram = Text()
        ram.append_text(make_bar(mem.percent, width=20))
        ram.append(f"  {mem.used/gib:5.1f}/{mem.total/gib:4.0f}G ({mem.percent:3.0f}%)",
                   style=pct_color(mem.percent))
        t.add_row("RAM", ram)

        sw = Text()
        sw.append_text(make_bar(swap.percent, width=20))
        sw.append(f"  {swap.used/gib:5.1f}/{swap.total/gib:4.0f}G ({swap.percent:3.0f}%)",
                  style=pct_color(swap.percent))
        t.add_row("Swap", sw)

        detail = Text()
        detail.append(f"avail {mem.available/gib:.1f}G", style="green")
        cached = getattr(mem, "cached", 0)
        buffers = getattr(mem, "buffers", 0)
        detail.append(f"   cache {cached/gib:.1f}G", style="grey70")
        detail.append(f"   buf {buffers/gib:.1f}G", style="grey70")

        lines = [t, Text(""), detail]
        temps = [value for _, value in dimms or []]
        if temps:
            low, high = min(temps), max(temps)
            dimm = Text()
            dimm.append(f"DIMM {low:.0f}-{high:.0f}°C", style=cpu_temp_color(high))
            dimm.append(f"   {len(temps)} modules", style="grey62")
            lines += [Text(""), dimm]

        return Panel(Group(*lines),
                     title="[bold cyan]Memory[/bold cyan]", title_align="left",
                     border_style="cyan", padding=(0, 1))


# --------------------------------------------------------------------------- #
# Disk
# --------------------------------------------------------------------------- #

NVME_TEMP_WARN = 70.0
NVME_TEMP_CRIT = 80.0


def nvme_temps(sensors: dict) -> list:
    """One composite temperature per NVMe drive, in the order the kernel lists them."""
    return [r.current for r in sensors.get("nvme", [])
            if r.label == "Composite" and _plausible(r.current)]


class DiskMonitor:
    def __init__(self, read_sensors=_read_sensors) -> None:
        self._read_sensors = read_sensors
        self._prev_io = None
        self._prev_time = None

    def render(self) -> Panel:
        gib = 1024 ** 3
        table = Table.grid(expand=True, padding=(0, 1))
        table.add_column(style="white", no_wrap=True)          # mount
        table.add_column(no_wrap=True)                          # bar
        table.add_column(justify="right", style="grey70", no_wrap=True)  # sizes

        # One row per device: a filesystem mounted at several places (for
        # example /data bind-mounted over /var/lib/docker) would repeat its row.
        seen = set()
        for part in psutil.disk_partitions(all=False):
            device = part.device if part.device.startswith("/dev/") else None
            if part.mountpoint in seen or (device and device in seen):
                continue
            seen.update(filter(None, (device, part.mountpoint)))
            try:
                usage = psutil.disk_usage(part.mountpoint)
            except (PermissionError, OSError):
                continue
            pct = usage.percent
            mp = part.mountpoint if len(part.mountpoint) <= 16 else part.mountpoint[:15] + "…"
            bar = make_bar(pct, width=18, warn=80, crit=92)
            sizes = Text(f"{usage.used/gib:5.0f}/{usage.total/gib:4.0f}G {pct:3.0f}%",
                         style=pct_color(pct, 80, 92))
            table.add_row(mp, bar, sizes)

        lines = [table]
        io_line = self._io_line()
        if io_line:
            lines += [Text(""), io_line]
        temps_line = self._temps_line()
        if temps_line:
            lines.append(temps_line)
        return Panel(Group(*lines), title="[bold cyan]Disks[/bold cyan]", title_align="left",
                     border_style="cyan", padding=(0, 1))

    def _temps_line(self) -> Optional[Text]:
        try:
            temps = nvme_temps(self._read_sensors() or {})
        except Exception:  # noqa: BLE001 - a flaky sensor must not break the panel
            return None
        if not temps:
            return None
        line = Text("NVMe", style="grey70")
        for temp in temps:
            style = ("bold red" if temp >= NVME_TEMP_CRIT
                     else "yellow" if temp >= NVME_TEMP_WARN else "green")
            line.append(f" {temp:.0f}°", style=style)
        return line

    def _io_line(self) -> Optional[Text]:
        io = psutil.disk_io_counters()
        if not io:
            return None
        now = time.monotonic()
        line = None
        if self._prev_io is not None and self._prev_time is not None:
            dt = now - self._prev_time
            if dt > 0:
                rd = (io.read_bytes - self._prev_io.read_bytes) / dt
                wr = (io.write_bytes - self._prev_io.write_bytes) / dt
                line = Text()
                line.append("read ", style="grey70")
                line.append(human_rate(rd), style="green")
                line.append("   write ", style="grey70")
                line.append(human_rate(wr), style="magenta")
        self._prev_io = io
        self._prev_time = now
        return line


# --------------------------------------------------------------------------- #
# Network
# --------------------------------------------------------------------------- #

class NetworkMonitor:
    def __init__(self) -> None:
        self._prev = None
        self._prev_time = None

    def render(self) -> Panel:
        gib = 1024 ** 3
        io = psutil.net_io_counters()
        now = time.monotonic()

        rate = Text()
        if self._prev is not None and self._prev_time is not None:
            dt = now - self._prev_time
            if dt > 0:
                rx = (io.bytes_recv - self._prev.bytes_recv) / dt
                tx = (io.bytes_sent - self._prev.bytes_sent) / dt
                rate.append("↓ ", style="bold green")
                rate.append(human_rate(rx), style="green")
                rate.append("    ↑ ", style="bold magenta")
                rate.append(human_rate(tx), style="magenta")
        else:
            rate.append("measuring…", style="grey58")
        self._prev = io
        self._prev_time = now

        totals = Text()
        totals.append(f"total ↓ {io.bytes_recv/gib:.2f}G", style="grey70")
        totals.append(f"   ↑ {io.bytes_sent/gib:.2f}G", style="grey70")

        ifaces = Text()
        try:
            stats = psutil.net_if_stats()
            up = [f"{name} {s.speed}Mb" if s.speed else name
                  for name, s in stats.items() if s.isup and name != "lo"]
            if up:
                ifaces.append("up: " + "  ".join(up[:4]), style="cyan")
        except Exception:
            pass

        return Panel(Group(rate, Text(""), totals, ifaces),
                     title="[bold cyan]Network[/bold cyan]", title_align="left",
                     border_style="cyan", padding=(0, 1))


# --------------------------------------------------------------------------- #
# Cooling: fans and PCIe slot temperatures from the board's BMC
# --------------------------------------------------------------------------- #

SLOT_TEMP_WARN = 75.0
SLOT_TEMP_CRIT = 85.0


def _sensor_grid(cells: list, per_row: int = 3) -> Table:
    grid = Table.grid(expand=True, padding=(0, 2))
    for _ in range(per_row):
        grid.add_column(ratio=1, no_wrap=True)
    for i in range(0, len(cells), per_row):
        row = cells[i:i + per_row]
        grid.add_row(*(row + [Text("")] * (per_row - len(row))))
    return grid


def render_cooling(board: dict) -> Optional[Panel]:
    """Fan speeds and slot temperatures, or None when the board reports neither."""
    fans, slots = board.get("fans") or [], board.get("slots") or []
    if not fans and not slots:
        return None
    lines: list = []
    if fans:
        cells = []
        for name, rpm in fans:
            cell = Text(f"{name.removesuffix('_FAN')} ", style="grey62")
            if rpm == 0:
                cell.append("0 stopped", style="bold yellow")
            else:
                cell.append(f"{rpm}", style="bold cyan")
            cells.append(cell)
        lines += [Text("Fans RPM", style="bold grey85"), _sensor_grid(cells)]
    if slots:
        cells = []
        for name, temp in slots:
            style = ("bold red" if temp >= SLOT_TEMP_CRIT
                     else "yellow" if temp >= SLOT_TEMP_WARN else "green")
            cell = Text(f"{name} ", style="grey62")
            cell.append(f"{temp:.0f}°", style=style)
            cells.append(cell)
        if lines:
            lines.append(Text(""))
        lines += [Text("PCIe slots °C", style="bold grey85"), _sensor_grid(cells)]
    return Panel(Group(*lines), title="[bold cyan]Cooling[/bold cyan]", title_align="left",
                 border_style="cyan", padding=(0, 1))


# --------------------------------------------------------------------------- #
# Header / footer
# --------------------------------------------------------------------------- #

def render_header(gpu_power: Optional[tuple] = None, xids: Optional[int] = None) -> Panel:
    # GPUDASH_HOST lets a screenshot or a container label the machine without
    # renaming it; the real hostname is the default.
    hostname = os.environ.get("GPUDASH_HOST") or os.uname().nodename
    now = datetime.now()
    boot = datetime.fromtimestamp(psutil.boot_time())
    up = now - boot
    days, rem = up.days, up.seconds
    hours, rem = divmod(rem, 3600)
    minutes, _ = divmod(rem, 60)

    left = Text()
    left.append(" GPUDASH ", style="bold white on dark_red")
    left.append(f"  {hostname}", style="bold cyan")

    right = Text()
    if gpu_power is not None:
        draw, limit = gpu_power
        pct = draw / limit * 100.0 if limit else 0.0
        right.append(f"GPU {draw:.0f}/{limit:.0f} W", style="bold " + pct_color(pct, 80, 95))
        right.append("    ")
    if xids is not None:
        right.append(f"Xid {xids}", style="bold red" if xids else "green")
        right.append("    ")
    right.append(f"up {days}d {hours}h {minutes}m", style="grey70")
    right.append("    ")
    right.append(now.strftime("%Y-%m-%d %H:%M:%S"), style="bold white")

    grid = Table.grid(expand=True)
    grid.add_column(justify="left")
    grid.add_column(justify="right")
    grid.add_row(left, right)
    return Panel(grid, border_style="dark_red", padding=(0, 1))


def render_footer() -> Text:
    return Text.from_markup(
        " [bold]q[/bold] quit   [bold]Ctrl-C[/bold] quit   "
        "refresh every %.0fs   auto-reloads on update" % REFRESH_SECONDS,
        style="grey58",
    )


# --------------------------------------------------------------------------- #
# Live self-reload: re-exec the process when its own source file changes, so a
# console session always runs the latest deployed code without manual restart.
# --------------------------------------------------------------------------- #

def _source_path() -> str:
    return os.path.abspath(__file__)


def _source_files() -> list:
    """Every file whose change should restart the dashboard."""
    return [_source_path(), os.path.abspath(gpujobs.__file__),
            os.path.abspath(boardhealth.__file__)]


def _source_mtime() -> float:
    newest = 0.0
    for path in _source_files():
        try:
            newest = max(newest, os.path.getmtime(path))
        except OSError:
            pass
    return newest


def _source_is_valid() -> bool:
    """Guard against re-exec'ing a half-written file (e.g. mid-scp or mid-pull)."""
    try:
        for path in _source_files():
            with open(path, "r", encoding="utf-8") as fh:
                compile(fh.read(), path, "exec")
        return True
    except (OSError, SyntaxError, ValueError):
        return False


def _reexec_self() -> None:
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os.execv(sys.executable, [sys.executable, _source_path()])


# --------------------------------------------------------------------------- #
# Console resolution
#
# On some server boards (a BMC's ASPEED VGA output, for instance) the kernel
# console cannot change mode at runtime: the monitor sends no EDID over the VGA
# cable, so the kernel picks 1024x768 at boot and only a kernel boot option
# could change that. kmscon is a userspace console that sets the display mode
# itself, so on a bare virtual console the dashboard re-runs itself inside
# kmscon at KMSCON_MODE. kmscon needs root (passwordless sudo); it runs the
# dashboard as the original user and restarts it when it exits. If kmscon is
# not installed or cannot start, the dashboard runs on the bare console.
#
#   GPUDASH_KMSCON_MODE       display mode to request   (default 1920x1200)
#   GPUDASH_KMSCON_FONT_SIZE  console font size          (default 12)
#   GPUDASH_NO_KMSCON=1       never relaunch under kmscon
# --------------------------------------------------------------------------- #

DEFAULT_KMSCON_MODE = "1920x1200"
DEFAULT_KMSCON_FONT_SIZE = 12


def kmscon_settings(env=None) -> tuple:
    """(mode, font size) for the console, from the environment or the defaults."""
    env = os.environ if env is None else env
    mode = env.get("GPUDASH_KMSCON_MODE") or DEFAULT_KMSCON_MODE
    try:
        font_size = int(env.get("GPUDASH_KMSCON_FONT_SIZE") or DEFAULT_KMSCON_FONT_SIZE)
    except ValueError:
        font_size = DEFAULT_KMSCON_FONT_SIZE
    return mode, font_size


KMSCON_MODE, KMSCON_FONT_SIZE = kmscon_settings()
KMSCON_ENV_FLAG = "GPUDASH_IN_KMSCON"
KMSCON_OPT_OUT = "GPUDASH_NO_KMSCON"


def console_vt(ttyname: Optional[str]) -> Optional[str]:
    """Return "ttyN" for a Linux virtual console device, otherwise None."""
    match = re.fullmatch(r"/dev/(tty[0-9]+)", ttyname or "")
    return match.group(1) if match else None


def kmscon_command(vt: str, user: str, home: str, python: str, script: str,
                   kmscon: str, runuser: str) -> list:
    return [
        "sudo", "-n", kmscon, f"--vt={vt}", "--switchvt",
        "--no-use-original-mode", "--mode", KMSCON_MODE,
        "--font-size", str(KMSCON_FONT_SIZE),
        "--login", "--",
        runuser, "-u", user, "--",
        "/usr/bin/env", f"{KMSCON_ENV_FLAG}=1", f"HOME={home}", f"USER={user}",
        f"LOGNAME={user}", f"LANG={os.environ.get('LANG', 'C.UTF-8')}",
        "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        python, script,
    ]


def _sudo_write(path: str, value: str) -> None:
    try:
        subprocess.run(["sudo", "-n", "tee", path], input=value, text=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.SubprocessError):
        pass


def ensure_mode_listed(mode: str, drm_root: str = "/sys/class/drm", write=_sudo_write,
                       sleep=time.sleep, attempts: int = 10) -> bool:
    """Re-probe connected outputs until each one offers `mode`.

    At boot a BMC display transmitter may be probed before it can answer, and
    the kernel then offers only its generic list, which stops at 1024x768.
    kmscon falls back to that size when the requested mode is missing.
    Writing "detect" to the connector's status file probes it again.
    """
    def missing() -> list:
        found = []
        for status_path in sorted(glob.glob(os.path.join(drm_root, "card*-*", "status"))):
            connector = os.path.dirname(status_path)
            try:
                with open(status_path) as fh:
                    if fh.read().strip() != "connected":
                        continue
                with open(os.path.join(connector, "modes")) as fh:
                    if mode in fh.read().split():
                        continue
            except OSError:
                continue
            found.append(status_path)
        return found

    for _ in range(attempts):
        pending = missing()
        if not pending:
            return True
        for status_path in pending:
            write(status_path, "detect")
        sleep(0.5)
    return not missing()


def _stdin_ttyname() -> Optional[str]:
    try:
        return os.ttyname(sys.stdin.fileno())
    except (OSError, ValueError):
        return None


def relaunch_under_kmscon(env=None, ttyname=None, run=subprocess.run,
                          which=shutil.which, prepare=None) -> bool:
    """Run the dashboard inside kmscon. True means kmscon ran and we should exit."""
    env = os.environ if env is None else env
    if env.get(KMSCON_ENV_FLAG) or env.get(KMSCON_OPT_OUT, "").lower() in ("1", "true", "yes"):
        return False
    vt = console_vt(ttyname if ttyname is not None else _stdin_ttyname())
    kmscon, runuser, sudo = which("kmscon"), which("runuser"), which("sudo")
    if vt is None or not (kmscon and runuser and sudo):
        return False
    user = env.get("USER") or env.get("LOGNAME") or ""
    home = env.get("HOME") or os.path.expanduser("~")
    if not user:
        return False
    cmd = kmscon_command(vt, user=user, home=home, python=sys.executable,
                         script=_source_path(), kmscon=kmscon, runuser=runuser)
    if prepare is None:
        ensure_mode_listed(KMSCON_MODE)
    else:
        prepare()
    try:
        result = run(cmd)
    except OSError as exc:
        print(f"gpudash: kmscon failed to start: {exc}", file=sys.stderr)
        return False
    if result.returncode != 0:
        print(f"gpudash: kmscon exited with {result.returncode}; "
              "using the plain console", file=sys.stderr)
        return False
    return True


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #

class Dashboard:
    def __init__(self, tracker=None, board=None) -> None:
        # The tracker polls job stats on its own thread, and the board poller
        # reads IPMI and the kernel log on another; a test passes stubs.
        self.tracker = tracker if tracker is not None else gpujobs.JobTracker()
        self.board = board if board is not None else boardhealth.BoardPoller()
        self.cpu = CPUMonitor()
        self.mem = MemoryMonitor()
        self.disk = DiskMonitor()
        self.net = NetworkMonitor()

    def _layout(self) -> Layout:
        root = Layout()
        jobs = self.tracker.snapshot()
        # The GPU section is the star: it gets the lion's share of the screen.
        # The Jobs row appears only while something is holding a GPU.
        sections = [Layout(name="header", size=3), Layout(name="gpu", ratio=3)]
        if jobs:
            sections.append(Layout(name="jobs", size=jobs_panel_height(jobs)))
        sections += [
            Layout(name="sys", ratio=1),
            Layout(name="io", ratio=1),
            Layout(name="footer", size=1),
        ]
        root.split_column(*sections)
        board = self.board.snapshot()
        cooling = render_cooling(board)
        root["sys"].split_row(Layout(name="cpu", ratio=3), Layout(name="mem", ratio=2))
        io_row = [Layout(name="disk", ratio=1), Layout(name="net", ratio=1)]
        if cooling is not None:
            io_row.append(Layout(name="cooling", ratio=1))
        root["io"].split_row(*io_row)

        # The GPU panel runs nvidia-smi; the header sums the power it read.
        root["gpu"].update(GPUMonitor.render(labels=self.tracker.labels()))
        root["header"].update(render_header(total_gpu_power(GPUMonitor.last_gpus),
                                            board.get("xids")))
        if jobs:
            root["jobs"].update(render_jobs(jobs))
        root["cpu"].update(self.cpu.render())
        root["mem"].update(self.mem.render(dimms=board.get("dimms")))
        root["disk"].update(self.disk.render())
        root["net"].update(self.net.render())
        if cooling is not None:
            root["cooling"].update(cooling)
        root["footer"].update(Align.center(render_footer()))
        return root

    def run(self) -> None:
        # A signal handler must be async-signal-safe: it may interrupt the main
        # thread while it holds a lock, so it must NOT touch locking primitives
        # (e.g. threading.Event.set, which deadlocks). It only flips a plain
        # attribute here. The key-listener thread uses an Event, which is safe
        # because it runs in its own thread rather than in a signal handler.
        self._stop = False
        self._reexec = False
        self.tracker.start()
        self.board.start()

        def _handle_signal(signum, frame):
            self._stop = True

        signal.signal(signal.SIGINT, _handle_signal)
        try:
            signal.signal(signal.SIGTERM, _handle_signal)
        except (ValueError, OSError):
            pass

        # Central terminal setup so cooked mode is always restored -- including
        # right before a live-reload re-exec.
        fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        old_attrs = None
        if fd is not None:
            try:
                import termios
                import tty
                old_attrs = termios.tcgetattr(fd)
                tty.setcbreak(fd)
            except Exception:
                old_attrs = None

        key_stop = threading.Event()
        listener = threading.Thread(target=_key_listener, args=(key_stop,), daemon=True)
        listener.start()

        def should_stop() -> bool:
            return self._stop or key_stop.is_set()

        src_mtime = _source_mtime()
        reload_enabled = os.environ.get("GPUDASH_NO_RELOAD", "").lower() not in ("1", "true", "yes")

        try:
            with Live(self._layout(), screen=True, refresh_per_second=4,
                      redirect_stderr=False) as live:
                while not should_stop():
                    live.update(self._layout())

                    if reload_enabled and _source_mtime() > src_mtime + 0.001:
                        # Let an in-progress write (e.g. scp) settle, then only
                        # re-exec if the file is stable and valid Python.
                        candidate = _source_mtime()
                        time.sleep(0.4)
                        if _source_mtime() == candidate and _source_is_valid():
                            self._reexec = True
                            break
                        src_mtime = _source_mtime()

                    # Poll in short slices so q / Ctrl-C are near-instant.
                    slices = max(1, int(REFRESH_SECONDS / 0.1))
                    for _ in range(slices):
                        if should_stop() or self._reexec:
                            break
                        time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self._stop = True
            self.tracker.stop()
            self.board.stop()
            key_stop.set()
            listener.join(timeout=0.5)
            if fd is not None and old_attrs is not None:
                try:
                    import termios
                    termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
                except Exception:
                    pass

        if self._reexec:
            _reexec_self()


def _key_listener(stop: threading.Event) -> None:
    """Set the stop event when the user presses q or the terminal goes away.

    The terminal is already in cbreak mode (set centrally in Dashboard.run),
    so this only needs to read single keypresses. A closed terminal (for
    example when kmscon exits) reads as end of input; stopping then keeps the
    dashboard from running on with no screen.
    """
    if not sys.stdin.isatty():
        return
    while not stop.is_set():
        try:
            r, _, _ = select.select([sys.stdin], [], [], 0.25)
        except (OSError, ValueError):
            stop.set()
            return
        if r:
            try:
                ch = sys.stdin.read(1)
            except (OSError, ValueError):
                ch = ""
            if ch in ("q", "Q", ""):
                stop.set()
                return


def export_frame(path: str, width: int = 160, height: int = 48, tracker=None) -> None:
    """Render one live frame and save it as SVG.

    Used for the README screenshot: the monitors poll for real, the sparkline
    history is filled from those polls, and ``rich`` writes the frame as a
    vector image instead of us photographing a terminal.
    """
    GPUMonitor._history.clear()
    dashboard = Dashboard(tracker=tracker)
    # Token rates are differences between two polls, so take one before the
    # frames are drawn and one after, a real interval apart.
    dashboard.board.refresh()
    dashboard.tracker.discover()
    dashboard.tracker.poll()
    layout = dashboard._layout()
    for _ in range(12):
        time.sleep(0.15)
        layout = dashboard._layout()
    dashboard.tracker.poll()
    layout = dashboard._layout()

    console = Console(
        record=True,
        width=width,
        height=height,
        force_terminal=True,
        color_system="truecolor",
        file=io.StringIO(),
    )
    console.print(layout)
    console.save_svg(path, title="gpudash")
    print(f"wrote {path}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="gpudash",
        description="Full-screen console dashboard for NVIDIA GPUs and the host.",
    )
    parser.add_argument(
        "--export",
        metavar="PATH",
        help="write one live frame as an SVG image and exit",
    )
    parser.add_argument("--width", type=int, default=160, help="export width in columns")
    parser.add_argument("--height", type=int, default=48, help="export height in rows")
    args = parser.parse_args(argv)

    if args.export:
        export_frame(args.export, args.width, args.height)
        return

    if relaunch_under_kmscon():
        return
    if shutil.get_terminal_size((0, 0)).columns == 0:
        print("gpudash needs a real terminal (a TTY).", file=sys.stderr)
        sys.exit(1)
    Dashboard().run()


if __name__ == "__main__":
    main()
