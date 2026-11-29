"""Job discovery and serving stats: which model runs on which GPUs, and how hard."""
import json
from pathlib import Path

import gpujobs as gj

FIXTURES = Path(__file__).parent / "fixtures"

VLLM_ARGV = ["/usr/bin/python3", "/usr/local/bin/vllm", "serve", "/model",
             "--served-model-name", "example-model", "--host", "0.0.0.0",
             "--port", "5006", "--tensor-parallel-size", "2"]
LLAMA_ARGV = ["/opt/llama.cpp/build/bin/llama-server", "-m",
              "/models/Example-GGUF/Example-Q4_K_M.gguf", "--alias", "example-gguf",
              "--host", "127.0.0.1", "--port", "5007", "--metrics"]


# ------------------------------------------------------------- identify_server

def test_vllm_serve_gives_model_and_port():
    server = gj.identify_server(VLLM_ARGV)
    assert (server.engine, server.model, server.port) == ("vLLM", "example-model", 5006)


def test_vllm_without_a_served_name_uses_the_model_argument():
    server = gj.identify_server(["python3", "/usr/local/bin/vllm", "serve", "org/Some-Model"])
    assert (server.model, server.port) == ("Some-Model", 8000)


def test_vllm_api_server_module_is_recognised():
    argv = ["python3", "-m", "vllm.entrypoints.openai.api_server",
            "--model", "org/Other-Model", "--port", "9000"]
    server = gj.identify_server(argv)
    assert (server.engine, server.model, server.port) == ("vLLM", "Other-Model", 9000)


def test_equals_style_flags_are_read():
    argv = ["python3", "/usr/local/bin/vllm", "serve", "/model",
            "--served-model-name=eq-model", "--port=5010"]
    server = gj.identify_server(argv)
    assert (server.model, server.port) == ("eq-model", 5010)


def test_llama_server_prefers_the_alias():
    server = gj.identify_server(LLAMA_ARGV)
    assert (server.engine, server.model, server.port) == ("llama.cpp", "example-gguf", 5007)


def test_llama_server_without_alias_uses_the_file_name():
    server = gj.identify_server(["llama-server", "-m", "/models/Thing-Q4_K_M.gguf"])
    assert (server.model, server.port) == ("Thing-Q4_K_M", 8080)


def test_other_processes_are_not_servers():
    assert gj.identify_server(["python3", "train.py", "--port", "1"]) is None
    assert gj.identify_server(["VLLM::Worker_TP0"]) is None
    assert gj.identify_server([]) is None


# ----------------------------------------------------------------- find_server

def _proc_table(table):
    return lambda pid: table.get(pid)


def test_worker_is_traced_up_to_the_server_that_started_it():
    table = {
        300: (200, ["VLLM::Worker_TP0"]),
        200: (100, ["VLLM::EngineCore"]),
        100: (1, VLLM_ARGV),
    }
    root, server = gj.find_server(300, _proc_table(table))
    assert root == 100
    assert server.model == "example-model"


def test_a_process_that_is_the_server_is_its_own_root():
    root, server = gj.find_server(50, _proc_table({50: (1, LLAMA_ARGV)}))
    assert (root, server.engine) == (50, "llama.cpp")


def test_unrelated_process_has_no_server():
    table = {9: (8, ["python3", "train.py"]), 8: (1, ["bash"])}
    assert gj.find_server(9, _proc_table(table)) is None


def test_vanished_process_has_no_server():
    assert gj.find_server(404, _proc_table({})) is None


def test_parent_loop_does_not_hang():
    table = {5: (6, ["a"]), 6: (5, ["b"])}
    assert gj.find_server(5, _proc_table(table)) is None


# ------------------------------------------------------------ owner_from_cgroup

DOCKER_ID = "ab" * 32


def test_docker_cgroup_resolves_to_the_container_name():
    text = f"0::/system.slice/docker-{DOCKER_ID}.scope\n"
    assert gj.owner_from_cgroup(text, {DOCKER_ID: "my-model"}) == "my-model"


def test_docker_cgroup_without_a_name_shows_a_short_id():
    text = f"0::/system.slice/docker-{DOCKER_ID}.scope\n"
    assert gj.owner_from_cgroup(text, {}) == "docker:" + DOCKER_ID[:12]


def test_systemd_service_cgroup_gives_the_unit():
    assert gj.owner_from_cgroup("0::/system.slice/my-llm.service\n", {}) == "my-llm.service"


def test_login_session_has_no_owner():
    assert gj.owner_from_cgroup("0::/user.slice/user-1000.slice/session-3.scope\n", {}) == ""


# --------------------------------------------------------------- parse_metrics

def test_metrics_are_parsed_with_labels():
    samples = gj.parse_metrics((FIXTURES / "vllm_metrics.txt").read_text())
    stop = [v for labels, v in samples["vllm:request_success_total"]
            if labels.get("finished_reason") == "stop"]
    assert stop == [4.0]
    assert samples["vllm:generation_tokens_total"][0][1] == 758.0


def test_scientific_notation_and_unlabelled_metrics_parse():
    samples = gj.parse_metrics((FIXTURES / "llamacpp_metrics.txt").read_text())
    assert samples["llamacpp:prompt_tokens_total"] == [({}, 3423030.0)]


def test_garbage_lines_are_ignored():
    assert gj.parse_metrics("not a metric\n# comment\nok 1\nbad{ nope\n") == {"ok": [({}, 1.0)]}


# -------------------------------------------------------------------- counters

def test_vllm_counters_from_real_output():
    c = gj.vllm_counters(gj.parse_metrics((FIXTURES / "vllm_metrics.txt").read_text()))
    assert c["running"] == 0
    assert c["waiting"] == 0
    assert c["kv_pct"] == 0.0
    assert c["prompt_tokens"] == 251403.0
    assert c["gen_tokens"] == 758.0
    assert c["errors"] == 0
    assert c["ttft_count"] == 4.0
    assert round(c["ttft_sum"], 2) == 13.34


def test_vllm_kv_cache_fraction_becomes_a_percentage():
    text = 'vllm:kv_cache_usage_perc{engine="0"} 0.37\n'
    assert gj.vllm_counters(gj.parse_metrics(text))["kv_pct"] == 37.0


def test_vllm_counters_sum_over_engines():
    text = ('vllm:num_requests_running{engine="0"} 2\n'
            'vllm:num_requests_running{engine="1"} 3\n')
    assert gj.vllm_counters(gj.parse_metrics(text))["running"] == 5


def test_llamacpp_counters_from_real_output():
    samples = gj.parse_metrics((FIXTURES / "llamacpp_metrics.txt").read_text())
    slots = json.loads((FIXTURES / "llamacpp_slots.json").read_text())
    c = gj.llamacpp_counters(samples, slots)
    assert c["running"] == 1
    assert c["slots"] == 4
    assert c["waiting"] == 0
    assert c["gen_tokens"] == 426145.0
    assert c["prompt_tokens"] == 3423030.0
    assert c["errors"] is None
    assert c["kv_pct"] is None


def test_llamacpp_without_slots_falls_back_to_the_processing_gauge():
    samples = gj.parse_metrics((FIXTURES / "llamacpp_metrics.txt").read_text())
    c = gj.llamacpp_counters(samples, None)
    assert c["running"] == 1
    assert c["slots"] is None


# ---------------------------------------------------------------------- derive

def test_token_rates_come_from_counter_deltas():
    prev = {"gen_tokens": 1000.0, "prompt_tokens": 5000.0, "ttft_sum": 1.0, "ttft_count": 2.0}
    cur = {"gen_tokens": 1900.0, "prompt_tokens": 8000.0, "ttft_sum": 2.2, "ttft_count": 5.0}
    stats = gj.derive(prev, cur, dt=3.0)
    assert stats["out_tps"] == 300.0
    assert stats["in_tps"] == 1000.0
    assert round(stats["ttft"], 3) == 0.4


def test_first_sample_has_no_rates_but_a_lifetime_ttft():
    stats = gj.derive(None, {"gen_tokens": 9.0, "prompt_tokens": 9.0,
                             "ttft_sum": 13.0, "ttft_count": 4.0}, dt=3.0)
    assert stats["out_tps"] is None
    assert stats["in_tps"] is None
    assert stats["ttft"] == 3.25


def test_a_restarted_server_does_not_show_negative_rates():
    prev = {"gen_tokens": 5000.0, "prompt_tokens": 5000.0}
    cur = {"gen_tokens": 10.0, "prompt_tokens": 20.0}
    stats = gj.derive(prev, cur, dt=3.0)
    assert stats["out_tps"] is None
    assert stats["in_tps"] is None


def test_no_new_requests_means_no_new_ttft():
    prev = {"gen_tokens": 1.0, "prompt_tokens": 1.0, "ttft_sum": 2.0, "ttft_count": 4.0}
    cur = {"gen_tokens": 1.0, "prompt_tokens": 1.0, "ttft_sum": 2.0, "ttft_count": 4.0}
    assert gj.derive(prev, cur, dt=3.0)["ttft"] is None


def test_engines_without_ttft_report_none():
    assert gj.derive({"gen_tokens": 1.0, "prompt_tokens": 1.0},
                     {"gen_tokens": 4.0, "prompt_tokens": 1.0}, dt=3.0)["ttft"] is None


# ------------------------------------------------------------------ formatting

def test_gpu_lists_collapse_into_ranges():
    assert gj.format_gpus([0, 1, 2, 3]) == "0-3"
    assert gj.format_gpus([4, 5]) == "4,5"
    assert gj.format_gpus([3]) == "3"
    assert gj.format_gpus([0, 1, 2, 5, 7, 8, 9]) == "0-2,5,7-9"
    assert gj.format_gpus([]) == "-"


def test_uptime_is_short_and_readable():
    assert gj.format_uptime(42) == "42s"
    assert gj.format_uptime(11 * 60 + 5) == "11m"
    assert gj.format_uptime(6 * 3600 + 12 * 60) == "6h12m"
    assert gj.format_uptime(3 * 86400 + 4 * 3600) == "3d4h"
    assert gj.format_uptime(None) == "-"


# ------------------------------------------------------------------ group_jobs

def _apps():
    return {
        "GPU-a": [{"pid": 300, "name": "VLLM::Worker_TP0", "mem": 91000}],
        "GPU-b": [{"pid": 301, "name": "VLLM::Worker_TP1", "mem": 91000}],
        "GPU-c": [{"pid": 50, "name": "llama-server", "mem": 55000}],
        "GPU-d": [{"pid": 50, "name": "llama-server", "mem": 68000},
                  {"pid": 77, "name": "python3", "mem": 900}],
    }


def _group(**overrides):
    table = {
        300: (200, ["VLLM::Worker_TP0"]), 301: (200, ["VLLM::Worker_TP1"]),
        200: (100, ["VLLM::EngineCore"]), 100: (1, VLLM_ARGV),
        50: (1, LLAMA_ARGV),
        77: (1, ["python3", "/home/ops/train.py", "--epochs", "3"]),
    }
    cgroups = {100: f"0::/system.slice/docker-{DOCKER_ID}.scope\n",
               50: "0::/system.slice/my-llm.service\n",
               77: "0::/user.slice/user-1000.slice/session-3.scope\n"}
    kwargs = dict(
        apps=_apps(),
        gpu_index={"GPU-a": 4, "GPU-b": 5, "GPU-c": 0, "GPU-d": 1},
        read_proc=_proc_table(table),
        read_cgroup=lambda pid: cgroups.get(pid, ""),
        container_names={DOCKER_ID: "my-model"},
        start_time=lambda pid: {100: 1000.0, 50: 400.0, 77: 990.0}.get(pid),
    )
    kwargs.update(overrides)
    return gj.group_jobs(**kwargs)


def test_workers_on_several_gpus_form_one_job():
    jobs = {job.model: job for job in _group()}
    vllm = jobs["example-model"]
    assert vllm.engine == "vLLM"
    assert vllm.gpus == [4, 5]
    assert vllm.port == 5006
    assert vllm.owner == "my-model"
    assert vllm.started == 1000.0
    assert vllm.pids == {300, 301}


def test_one_process_on_several_gpus_is_one_job():
    jobs = {job.model: job for job in _group()}
    llama = jobs["example-gguf"]
    assert (llama.engine, llama.gpus, llama.owner) == ("llama.cpp", [0, 1], "my-llm.service")
    assert llama.mem_mib == 55000 + 68000


def test_an_unrecognised_process_is_still_listed_by_its_script():
    jobs = {job.model: job for job in _group()}
    other = jobs["train.py"]
    assert (other.engine, other.port, other.gpus) == ("process", None, [1])


def test_jobs_are_ordered_by_their_first_gpu():
    assert [job.model for job in _group()] == ["example-gguf", "train.py", "example-model"]


def test_pid_labels_map_each_gpu_process_to_its_model():
    labels = gj.pid_labels(_group())
    assert labels[300] == "example-model"
    assert labels[50] == "example-gguf"
    assert labels[77] == "train.py"


def test_no_apps_means_no_jobs():
    assert _group(apps={}) == []


# -------------------------------------------------------------- fetch_counters

def _job(engine="vLLM", port=5006, key="k"):
    return gj.Job(key=key, model="m", engine=engine, port=port, owner="", started=None)


def test_fetch_reads_a_vllm_endpoint():
    text = (FIXTURES / "vllm_metrics.txt").read_text()
    counters = gj.fetch_counters(_job(), http_get=lambda port, path: text)
    assert counters["gen_tokens"] == 758.0


def test_fetch_reads_llamacpp_metrics_and_slots():
    pages = {"/metrics": (FIXTURES / "llamacpp_metrics.txt").read_text(),
             "/slots": (FIXTURES / "llamacpp_slots.json").read_text()}
    counters = gj.fetch_counters(_job("llama.cpp", 5007),
                                 http_get=lambda port, path: pages[path])
    assert (counters["running"], counters["slots"]) == (1, 4)


def test_fetch_survives_a_slots_endpoint_that_is_switched_off():
    pages = {"/metrics": (FIXTURES / "llamacpp_metrics.txt").read_text(),
             "/slots": '{"error": "disabled"}'}
    counters = gj.fetch_counters(_job("llama.cpp", 5007),
                                 http_get=lambda port, path: pages[path])
    assert (counters["running"], counters["slots"]) == (1, None)


def test_fetch_returns_none_when_the_server_does_not_answer():
    assert gj.fetch_counters(_job(), http_get=lambda port, path: None) is None


def test_fetch_skips_jobs_without_a_port():
    calls = []
    assert gj.fetch_counters(_job("process", None),
                             http_get=lambda port, path: calls.append(path)) is None
    assert calls == []


# ------------------------------------------------------------------ JobTracker

class _Feed:
    """Scripted counter snapshots and a clock that advances 3 s per poll."""

    def __init__(self, snapshots):
        self.snapshots = list(snapshots)
        self.now = 1000.0

    def fetch(self, job):
        return self.snapshots.pop(0)

    def clock(self):
        self.now += 3.0
        return self.now


def _tracker(feed, apps=None):
    apps = {"GPU-a": [{"pid": 100, "name": "vllm", "mem": 5}]} if apps is None else apps
    state = {"apps": apps}
    tracker = gj.JobTracker(
        query_gpus=lambda: (state["apps"], {"GPU-a": 0}),
        read_proc=_proc_table({100: (1, VLLM_ARGV)}),
        read_cgroup=lambda pid: "",
        container_names=lambda: {},
        start_time=lambda pid: 900.0,
        fetch=feed.fetch,
        clock=feed.clock,
    )
    return tracker, state


def _counters(gen, prompt=0.0, ttft_sum=0.0, ttft_count=0.0, running=0):
    return {"running": running, "waiting": 0, "slots": None, "kv_pct": 10.0,
            "prompt_tokens": prompt, "gen_tokens": gen, "ttft_sum": ttft_sum,
            "ttft_count": ttft_count, "errors": 0}


def test_tracker_reports_rates_after_the_second_poll():
    feed = _Feed([_counters(100.0), _counters(700.0, running=2)])
    tracker, _ = _tracker(feed)
    tracker.discover()
    tracker.poll()
    (job, stats, history), = tracker.snapshot()
    assert job.model == "example-model"
    assert stats["available"] is True
    assert stats["out_tps"] is None
    assert history == []

    tracker.poll()
    (_, stats, history), = tracker.snapshot()
    assert stats["out_tps"] == 200.0
    assert stats["running"] == 2
    assert history == [200.0]


def test_tracker_holds_the_last_latency_while_idle():
    feed = _Feed([_counters(1.0, ttft_sum=1.0, ttft_count=2.0),
                  _counters(2.0, ttft_sum=2.5, ttft_count=5.0),
                  _counters(2.0, ttft_sum=2.5, ttft_count=5.0)])
    tracker, _ = _tracker(feed)
    tracker.discover()
    tracker.poll()
    tracker.poll()
    assert tracker.snapshot()[0][1]["ttft"] == 0.5
    tracker.poll()
    assert tracker.snapshot()[0][1]["ttft"] == 0.5


def test_tracker_marks_a_silent_server_unavailable_and_recovers_cleanly():
    feed = _Feed([_counters(100.0), None, _counters(9000.0), _counters(9300.0)])
    tracker, _ = _tracker(feed)
    tracker.discover()
    tracker.poll()
    tracker.poll()
    assert tracker.snapshot()[0][1] == {"available": False}
    tracker.poll()  # first sample after the gap: no rate across the outage
    assert tracker.snapshot()[0][1]["out_tps"] is None
    tracker.poll()
    assert tracker.snapshot()[0][1]["out_tps"] == 100.0


def test_tracker_forgets_jobs_that_left_the_gpus():
    feed = _Feed([_counters(1.0)])
    tracker, state = _tracker(feed)
    tracker.discover()
    tracker.poll()
    assert tracker.labels() == {100: "example-model"}
    state["apps"] = {}
    tracker.discover()
    assert tracker.snapshot() == []
    assert tracker.labels() == {}
    assert tracker._stats == {} and tracker._prev == {} and tracker._history == {}
