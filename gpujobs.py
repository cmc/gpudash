"""Which model is on which GPU, and how hard it is working.

``gpudash`` shows cards per GPU; this module answers the question behind them:
what job owns these cards, and is it serving? It

* traces every GPU process up to the inference server that started it
  (vLLM or llama.cpp) and reads the model name and port from its command line,
* names the owner (Docker container or systemd unit) from the cgroup, and
* polls the server's local Prometheus endpoint for requests, token rates,
  time to first token and KV-cache fill.

Everything here is a pure function with its inputs injected, plus one
``JobTracker`` that runs them on a background thread so a slow server never
stalls the screen.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

DISCOVERY_SECONDS = 10.0
METRICS_SECONDS = 3.0
HTTP_TIMEOUT = 1.0
HISTORY_MAX = 120


# --------------------------------------------------------------------------- #
# Recognising an inference server from its command line
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Server:
    engine: str            # "vLLM" | "llama.cpp"
    model: str
    port: int


def _flag(argv: list, *names: str) -> Optional[str]:
    """Value of ``--name value`` or ``--name=value``; the first match wins."""
    for i, arg in enumerate(argv):
        for name in names:
            if arg == name and i + 1 < len(argv):
                return argv[i + 1]
            if arg.startswith(name + "="):
                return arg.split("=", 1)[1]
    return None


def _port(argv: list, default: int) -> int:
    try:
        return int(_flag(argv, "--port") or default)
    except ValueError:
        return default


def _short_model(path: str) -> str:
    """`org/Some-Model` -> `Some-Model`; `/models/x.gguf` -> `x`."""
    name = path.rstrip("/").rsplit("/", 1)[-1]
    return name[:-5] if name.lower().endswith(".gguf") else name


def identify_server(argv: list) -> Optional[Server]:
    """Return the server a command line starts, or None for anything else."""
    if not argv:
        return None
    base = [os.path.basename(a) for a in argv[:4]]

    if "llama-server" in base[:1]:
        model = _flag(argv, "--alias", "-a")
        if not model:
            source = _flag(argv, "-m", "--model", "-hf", "--hf-repo")
            model = _short_model(source) if source else "llama.cpp"
        return Server("llama.cpp", model, _port(argv, 8080))

    is_cli = "vllm" in base and "serve" in argv[:4]
    is_module = "vllm.entrypoints.openai.api_server" in argv
    if is_cli or is_module:
        model = _flag(argv, "--served-model-name")
        if not model:
            source = _flag(argv, "--model")
            if not source and is_cli:
                after = argv[argv.index("serve") + 1:]
                source = after[0] if after and not after[0].startswith("-") else None
            model = _short_model(source) if source else "vLLM"
        return Server("vLLM", model, _port(argv, 8000))

    return None


ProcReader = Callable[[int], Optional[tuple]]


def find_server(pid: int, read_proc: ProcReader, max_depth: int = 8) -> Optional[tuple]:
    """Walk up from a GPU process to the server that owns it.

    ``read_proc(pid)`` returns ``(ppid, argv)`` or None when the process is
    gone. Returns ``(root_pid, Server)`` or None.
    """
    seen = set()
    while pid and pid > 1 and pid not in seen and len(seen) < max_depth:
        seen.add(pid)
        info = read_proc(pid)
        if info is None:
            return None
        ppid, argv = info
        server = identify_server(list(argv or []))
        if server is not None:
            return pid, server
        pid = ppid
    return None


_DOCKER_RE = re.compile(r"docker[-/]([0-9a-f]{64})")
_UNIT_RE = re.compile(r"/([^/\s]+\.service)(?:/|$)", re.MULTILINE)


def owner_from_cgroup(text: str, container_names: Optional[dict] = None) -> str:
    """Container name or systemd unit that owns a process; "" for a login shell."""
    match = _DOCKER_RE.search(text or "")
    if match:
        cid = match.group(1)
        return (container_names or {}).get(cid) or "docker:" + cid[:12]
    match = _UNIT_RE.search(text or "")
    if match and not match.group(1).startswith("user@"):
        return match.group(1)
    return ""


# --------------------------------------------------------------------------- #
# Prometheus text -> numbers
# --------------------------------------------------------------------------- #

_SAMPLE_RE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)$")
_LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_metrics(text: str) -> dict:
    """``{metric: [(labels, value), ...]}`` from Prometheus exposition text."""
    out: dict = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE_RE.match(line)
        if not match:
            continue
        name, labels, raw = match.groups()
        try:
            value = float(raw)
        except ValueError:
            continue
        out.setdefault(name, []).append((dict(_LABEL_RE.findall(labels or "")), value))
    return out


def _total(samples: dict, name: str, **where: str) -> Optional[float]:
    rows = [v for labels, v in samples.get(name, [])
            if all(labels.get(k) == want for k, want in where.items())]
    return sum(rows) if rows else None


def vllm_counters(samples: dict) -> dict:
    kv = _total(samples, "vllm:kv_cache_usage_perc")
    if kv is None:  # older releases
        kv = _total(samples, "vllm:gpu_cache_usage_perc")
    engines = max(1, len(samples.get("vllm:kv_cache_usage_perc", [])
                         or samples.get("vllm:gpu_cache_usage_perc", [])))
    running = _total(samples, "vllm:num_requests_running")
    waiting = _total(samples, "vllm:num_requests_waiting")
    errors = _total(samples, "vllm:request_success_total", finished_reason="error")
    return {
        "running": int(running) if running is not None else None,
        "waiting": int(waiting) if waiting is not None else None,
        "slots": None,
        "kv_pct": None if kv is None else round(kv / engines * 100.0, 1),
        "prompt_tokens": _total(samples, "vllm:prompt_tokens_total"),
        "gen_tokens": _total(samples, "vllm:generation_tokens_total"),
        "ttft_sum": _total(samples, "vllm:time_to_first_token_seconds_sum"),
        "ttft_count": _total(samples, "vllm:time_to_first_token_seconds_count"),
        "errors": int(errors) if errors is not None else None,
    }


def llamacpp_counters(samples: dict, slots: Optional[list]) -> dict:
    if slots:
        running: Optional[int] = sum(1 for s in slots if s.get("is_processing"))
        total: Optional[int] = len(slots)
    else:
        gauge = _total(samples, "llamacpp:requests_processing")
        running = int(gauge) if gauge is not None else None
        total = None
    deferred = _total(samples, "llamacpp:requests_deferred")
    return {
        "running": running,
        "waiting": int(deferred) if deferred is not None else None,
        "slots": total,
        "kv_pct": None,
        "prompt_tokens": _total(samples, "llamacpp:prompt_tokens_total"),
        "gen_tokens": _total(samples, "llamacpp:tokens_predicted_total"),
        "ttft_sum": None,
        "ttft_count": None,
        "errors": None,
    }


def _rate(prev: Optional[dict], cur: dict, key: str, dt: float) -> Optional[float]:
    if not prev or dt <= 0:
        return None
    a, b = prev.get(key), cur.get(key)
    if a is None or b is None or b < a:  # b < a: the server restarted
        return None
    return (b - a) / dt


def derive(prev: Optional[dict], cur: dict, dt: float) -> dict:
    """Rates and latency for one poll window from two counter snapshots."""
    ttft: Optional[float] = None
    s, n = cur.get("ttft_sum"), cur.get("ttft_count")
    if s is not None and n:
        if prev is None:
            ttft = s / n  # lifetime average until there is a window to measure
        else:
            ds = s - (prev.get("ttft_sum") or 0.0)
            dn = n - (prev.get("ttft_count") or 0.0)
            if dn > 0 and ds >= 0:
                ttft = ds / dn
    return {
        "out_tps": _rate(prev, cur, "gen_tokens", dt),
        "in_tps": _rate(prev, cur, "prompt_tokens", dt),
        "ttft": ttft,
    }


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #

def format_gpus(indices: list) -> str:
    """[0,1,2,3] -> "0-3"; a pair stays "4,5" because "4-5" saves nothing."""
    if not indices:
        return "-"
    values = sorted(set(indices))
    runs, start, prev = [], values[0], values[0]
    for v in values[1:] + [None]:
        if v is not None and v == prev + 1:
            prev = v
            continue
        if prev - start >= 2:
            runs.append(f"{start}-{prev}")
        else:
            runs.extend(str(x) for x in range(start, prev + 1))
        if v is not None:
            start = prev = v
    return ",".join(runs)


def format_uptime(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "-"
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h{(s % 3600) // 60}m"
    return f"{s // 86400}d{(s % 86400) // 3600}h"


# --------------------------------------------------------------------------- #
# Grouping GPU processes into jobs
# --------------------------------------------------------------------------- #

@dataclass
class Job:
    key: str
    model: str
    engine: str                      # "vLLM" | "llama.cpp" | "process"
    port: Optional[int]
    owner: str
    started: Optional[float]         # epoch seconds
    gpus: list = field(default_factory=list)
    pids: set = field(default_factory=set)
    mem_mib: int = 0


def _process_label(argv: list, fallback: str) -> str:
    """A readable name for a GPU process that is not a known server."""
    args = [a for a in (argv or []) if a]
    if not args:
        return fallback
    head = os.path.basename(args[0])
    if re.fullmatch(r"python[0-9.]*", head):
        for arg in args[1:]:
            if arg == "-m":
                continue
            if not arg.startswith("-"):
                return os.path.basename(arg)
    return head or fallback


def group_jobs(apps: dict, gpu_index: dict, read_proc: ProcReader,
               read_cgroup: Callable[[int], str], container_names: dict,
               start_time: Callable[[int], Optional[float]]) -> list:
    """Collapse per-GPU process lists into one ``Job`` per server.

    ``apps`` is gpudash's ``{gpu_uuid: [{pid, name, mem}, ...]}``.
    """
    jobs: dict = {}
    for uuid, procs in apps.items():
        index = gpu_index.get(uuid)
        for proc in procs:
            pid = proc["pid"]
            found = find_server(pid, read_proc)
            if found:
                root, server = found
                key = f"{server.engine}:{server.port}:{root}"
                model, engine, port = server.model, server.engine, server.port
            else:
                root = pid
                key = f"process:{pid}"
                info = read_proc(pid)
                model = _process_label(info[1] if info else [], proc.get("name") or str(pid))
                engine, port = "process", None
            job = jobs.get(key)
            if job is None:
                job = jobs[key] = Job(
                    key=key, model=model, engine=engine, port=port,
                    owner=owner_from_cgroup(read_cgroup(root), container_names),
                    started=start_time(root),
                )
            job.pids.add(pid)
            job.mem_mib += int(proc.get("mem") or 0)
            if index is not None and index not in job.gpus:
                job.gpus.append(index)
    for job in jobs.values():
        job.gpus.sort()
    return sorted(jobs.values(), key=lambda j: (j.gpus[0] if j.gpus else 999, j.model))


def pid_labels(jobs: list) -> dict:
    """``{pid: model}`` so a GPU card can name the model instead of the process."""
    return {pid: job.model for job in jobs for pid in job.pids}


# --------------------------------------------------------------------------- #
# Live system access (everything above is pure)
# --------------------------------------------------------------------------- #

def _read_proc(pid: int) -> Optional[tuple]:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            stat = fh.read().decode("utf-8", "replace")
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            argv = [a for a in fh.read().decode("utf-8", "replace").split("\0") if a]
        return ppid, argv
    except (OSError, ValueError, IndexError):
        return None


def _read_cgroup(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cgroup", "r", encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


def _start_time(pid: int) -> Optional[float]:
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001 - process gone or psutil unavailable
        return None


def _container_names() -> dict:
    try:
        result = subprocess.run(
            ["docker", "ps", "--no-trunc", "--format", "{{.ID}} {{.Names}}"],
            capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return {}
    names = {}
    for line in (result.stdout or "").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            names[parts[0]] = parts[1].strip()
    return names


def _query_gpus() -> tuple:
    """(apps, gpu_index) straight from nvidia-smi."""
    def run(args):
        try:
            r = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=3)
            return r.stdout if r.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    gpu_index = {}
    for line in run(["--query-gpu=index,uuid"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            gpu_index[parts[1]] = int(parts[0])
    apps: dict = {}
    for line in run(["--query-compute-apps=gpu_uuid,pid,process_name,used_memory"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[1].isdigit():
            mem = int(float(parts[3])) if parts[3].replace(".", "", 1).isdigit() else 0
            apps.setdefault(parts[0], []).append(
                {"pid": int(parts[1]), "name": os.path.basename(parts[2]), "mem": mem})
    return apps, gpu_index


def _http_get(port: int, path: str) -> Optional[str]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}",
                                    timeout=HTTP_TIMEOUT) as response:
            return response.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - any failure just means "no stats"
        return None


def fetch_counters(job: Job, http_get: Callable[[int, str], Optional[str]] = _http_get
                   ) -> Optional[dict]:
    """One counter snapshot for a job, or None when its endpoint does not answer."""
    if job.port is None:
        return None
    text = http_get(job.port, "/metrics")
    if text is None:
        return None
    samples = parse_metrics(text)
    if job.engine == "vLLM":
        return vllm_counters(samples)
    if job.engine == "llama.cpp":
        slots = None
        raw = http_get(job.port, "/slots")
        if raw:
            try:
                parsed = json.loads(raw)
                slots = parsed if isinstance(parsed, list) else None
            except ValueError:
                slots = None
        return llamacpp_counters(samples, slots)
    return None


class JobTracker:
    """Keeps the job list and their stats fresh on a background thread."""

    def __init__(self, query_gpus=_query_gpus, read_proc=_read_proc,
                 read_cgroup=_read_cgroup, container_names=_container_names,
                 start_time=_start_time, fetch=fetch_counters, clock=time.time) -> None:
        self._query_gpus = query_gpus
        self._read_proc = read_proc
        self._read_cgroup = read_cgroup
        self._container_names = container_names
        self._start_time = start_time
        self._fetch = fetch
        self._clock = clock
        self._lock = threading.Lock()
        self._jobs: list = []
        self._stats: dict = {}       # job.key -> row dict
        self._prev: dict = {}        # job.key -> (timestamp, counters)
        self._history: dict = {}     # job.key -> [out tok/s]
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # -- one step each, callable directly from tests -------------------------

    def discover(self) -> None:
        apps, gpu_index = self._query_gpus()
        jobs = group_jobs(apps, gpu_index, self._read_proc, self._read_cgroup,
                          self._container_names() if apps else {}, self._start_time)
        keys = {job.key for job in jobs}
        with self._lock:
            self._jobs = jobs
            for store in (self._stats, self._prev, self._history):
                for key in [k for k in store if k not in keys]:
                    del store[key]

    def poll(self) -> None:
        with self._lock:
            jobs = list(self._jobs)
        for job in jobs:
            now = self._clock()
            counters = self._fetch(job)
            with self._lock:
                if counters is None:
                    self._stats[job.key] = {"available": False}
                    self._prev.pop(job.key, None)
                    continue
                prev = self._prev.get(job.key)
                derived = derive(prev[1] if prev else None, counters,
                                 now - prev[0] if prev else 0.0)
                last = self._stats.get(job.key, {})
                if derived["ttft"] is None:  # hold the last measured latency
                    derived["ttft"] = last.get("ttft")
                self._prev[job.key] = (now, counters)
                history = self._history.setdefault(job.key, [])
                if derived["out_tps"] is not None:
                    history.append(derived["out_tps"])
                    del history[:-HISTORY_MAX]
                self._stats[job.key] = {"available": True, **counters, **derived}

    def snapshot(self) -> list:
        """Rows for rendering: ``[(Job, stats dict, out-tok/s history), ...]``."""
        with self._lock:
            return [(job, dict(self._stats.get(job.key, {})),
                     list(self._history.get(job.key, []))) for job in self._jobs]

    def labels(self) -> dict:
        with self._lock:
            return pid_labels(self._jobs)

    # -- background loop ------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="gpujobs", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        next_discovery = 0.0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                if started >= next_discovery:
                    self.discover()
                    next_discovery = started + DISCOVERY_SECONDS
                self.poll()
            except Exception:  # noqa: BLE001 - never let the tracker die
                pass
            self._stop.wait(max(0.2, METRICS_SECONDS - (time.monotonic() - started)))
