"""The Jobs panel, model names on GPU cards, and the CPU temperature readout."""
import io
import os
from collections import namedtuple

from rich.console import Console

import gpudash as gd
import gpujobs as gj

Temp = namedtuple("Temp", "label current high critical")


def _render(renderable, width=192) -> str:
    console = Console(file=io.StringIO(), width=width, record=True)
    console.print(renderable)
    return console.export_text()


def _job(model="example-model", engine="vLLM", gpus=(4, 5), owner="my-container",
         started=1000.0, port=5006):
    return gj.Job(key=model, model=model, engine=engine, port=port, owner=owner,
                  started=started, gpus=list(gpus), pids={1})


VLLM_STATS = {"available": True, "running": 3, "waiting": 1, "slots": None, "kv_pct": 37.0,
              "errors": 2, "out_tps": 412.4, "in_tps": 9120.0, "ttft": 0.312}
LLAMA_STATS = {"available": True, "running": 2, "waiting": 0, "slots": 4, "kv_pct": None,
               "errors": None, "out_tps": 186.0, "in_tps": 55.0, "ttft": None}


# ----------------------------------------------------------------- cell format

def test_requests_show_running_and_queued_for_vllm():
    assert gd.fmt_reqs(VLLM_STATS) == "3 +1 q"


def test_requests_show_busy_slots_for_llamacpp():
    assert gd.fmt_reqs(LLAMA_STATS) == "2 / 4"


def test_requests_without_a_queue_show_only_the_running_count():
    assert gd.fmt_reqs({"running": 0, "waiting": 0, "slots": None}) == "0"


def test_queued_requests_show_next_to_slots_too():
    assert gd.fmt_reqs({"running": 4, "waiting": 3, "slots": 4}) == "4 / 4 +3 q"


def test_requests_are_a_dash_when_unknown():
    assert gd.fmt_reqs({}) == "—"


def test_rates_are_compact():
    assert gd.fmt_rate(None) == "—"
    assert gd.fmt_rate(0.0) == "0"
    assert gd.fmt_rate(3.24) == "3.2"
    assert gd.fmt_rate(412.4) == "412"
    assert gd.fmt_rate(12345.0) == "12.3k"


# ------------------------------------------------------------------ jobs panel

def test_jobs_panel_names_the_model_engine_owner_and_gpus():
    out = _render(gd.render_jobs([(_job(), VLLM_STATS, [1.0, 2.0])], now=1000.0 + 23 * 60))
    for expected in ("example-model", "vLLM", "my-container", "4,5", "23m"):
        assert expected in out, expected


def test_jobs_panel_shows_live_serving_numbers():
    out = _render(gd.render_jobs([(_job(), VLLM_STATS, [])], now=2000.0))
    for expected in ("3 +1 q", "412", "9.1k", "0.31s", "37%", "2"):
        assert expected in out, expected


def test_jobs_panel_leaves_blanks_for_what_an_engine_cannot_report():
    job = _job("example-gguf", "llama.cpp", (0, 1, 2, 3), "my-llm.service")
    row = [line for line in _render(gd.render_jobs([(job, LLAMA_STATS, [])], now=2000.0)
                                    ).splitlines() if "example-gguf" in line][0]
    assert "2 / 4" in row and "0-3" in row and "186" in row
    assert row.count("—") == 3  # TTFT, KV and ERR


def test_jobs_panel_says_when_stats_are_unavailable():
    out = _render(gd.render_jobs([(_job(), {"available": False}, [])], now=2000.0))
    assert "example-model" in out
    assert "no stats" in out


def test_a_plain_process_is_listed_without_serving_numbers():
    job = _job("train.py", "process", (1,), "", port=None)
    out = _render(gd.render_jobs([(job, {}, [])], now=2000.0))
    assert "train.py" in out
    assert "no stats" not in out


def test_no_jobs_means_no_panel():
    assert gd.render_jobs([], now=1.0) is None
    assert gd.jobs_panel_height([]) == 0


def test_panel_height_fits_its_rows():
    rows = [(_job(), VLLM_STATS, [])] * 3
    assert gd.jobs_panel_height(rows) == 3 + 3  # borders + header + one line per job


def test_layout_gains_a_jobs_row_only_when_there_are_jobs():
    class Tracker:
        def __init__(self, rows):
            self.rows = rows

        def snapshot(self):
            return self.rows

        def labels(self):
            return {}

    dash = gd.Dashboard(tracker=Tracker([(_job(), VLLM_STATS, [])]))
    assert "example-model" in _render(dash._layout())
    idle = gd.Dashboard(tracker=Tracker([]))
    assert "Jobs" not in _render(idle._layout())


# --------------------------------------------------------- model names on cards

GPU = {"index": "4", "name": "Test GPU", "memory_used": 91000, "memory_total": 97000,
       "utilization": 50, "temperature": 60, "power": 200.0, "power_limit": 300.0,
       "uuid": "GPU-x"}
APPS = {"GPU-x": [{"pid": 300, "name": "VLLM::Worker_TP0", "mem": 91000}]}


def test_card_names_the_model_when_the_process_belongs_to_a_job():
    out = _render(gd.GPUMonitor._render_card(GPU, APPS, labels={300: "example-model"}), 70)
    assert "example-model" in out
    assert "VLLM::Worker_TP0" not in out


def test_card_keeps_the_process_name_without_a_job():
    out = _render(gd.GPUMonitor._render_card(GPU, APPS), 70)
    assert "VLLM::Worker_TP0" in out


# -------------------------------------------------------------- CPU temperature

def test_amd_cpu_temperature_is_tctl():
    sensors = {"nvme": [Temp("Composite", 37.8, 83.8, 87.8)],
               "k10temp": [Temp("Tctl", 54.75, None, None)]}
    assert gd.pick_cpu_temp(sensors) == 54.75


def test_intel_cpu_temperature_is_the_hottest_package():
    sensors = {"coretemp": [Temp("Package id 0", 61.0, 100.0, 100.0),
                            Temp("Core 0", 70.0, 100.0, 100.0),
                            Temp("Package id 1", 66.0, 100.0, 100.0)]}
    assert gd.pick_cpu_temp(sensors) == 66.0


def test_board_cpu_sensor_is_used_when_there_is_no_cpu_chip():
    assert gd.pick_cpu_temp({"asusec": [Temp("CPU Package", 54.0, None, None)]}) == 54.0


def test_no_cpu_sensor_gives_none():
    assert gd.pick_cpu_temp({"nvme": [Temp("Composite", 37.8, 83.8, 87.8)]}) is None
    assert gd.pick_cpu_temp({}) is None


def test_vrm_temperatures_are_collected_and_bogus_readings_dropped():
    sensors = {"asusec": [Temp("CPU Package", 54.0, None, None),
                          Temp("T_Sensor", -40.0, None, None),
                          Temp("VRM_E", 39.0, None, None), Temp("VRM_W", 41.0, None, None)]}
    assert gd.pick_vrm_temps(sensors) == [39.0, 41.0]


def test_cpu_temperature_colour_thresholds():
    assert gd.cpu_temp_color(54.0) == "green"
    assert gd.cpu_temp_color(80.0) == "yellow"
    assert gd.cpu_temp_color(90.0) == "bold red"


def test_cpu_panel_shows_the_temperature_and_vrms():
    cpu = gd.CPUMonitor(read_sensors=lambda: {
        "k10temp": [Temp("Tctl", 54.75, None, None)],
        "asusec": [Temp("VRM_E", 39.0, None, None), Temp("VRM_W", 41.0, None, None)]})
    out = _render(cpu.render(), 120)
    assert "55°C" in out
    assert "VRM 39° 41°" in out


def test_cpu_panel_without_sensors_shows_no_temperature():
    out = _render(gd.CPUMonitor(read_sensors=lambda: {}).render(), 120)
    assert "°C" not in out


def test_cpu_panel_survives_a_sensor_read_that_raises():
    def boom():
        raise OSError("sensors went away")

    assert "load" in _render(gd.CPUMonitor(read_sensors=boom).render(), 120)


# ------------------------------------------------------------------ auto-reload

def test_reload_watches_both_source_files(tmp_path, monkeypatch):
    main = tmp_path / "gpudash.py"
    jobs = tmp_path / "gpujobs.py"
    main.write_text("x = 1\n")
    jobs.write_text("y = 1\n")
    os.utime(main, (100, 100))
    os.utime(jobs, (200, 200))
    monkeypatch.setattr(gd, "_source_files", lambda: [str(main), str(jobs)])
    assert gd._source_mtime() == 200
    assert gd._source_is_valid() is True
    jobs.write_text("def broken(:\n")
    assert gd._source_is_valid() is False


# ------------------------------------------------------------- export wiring

def test_export_frame_measures_jobs_over_a_real_interval(tmp_path, monkeypatch):
    """A screenshot needs two polls to show token rates; export must take both."""
    calls = []

    class Tracker:
        def discover(self):
            calls.append("discover")

        def poll(self):
            calls.append("poll")

        def snapshot(self):
            return [(_job(), VLLM_STATS, [100.0, 400.0])] if calls.count("poll") >= 2 else []

        def labels(self):
            return {}

    monkeypatch.setattr(gd.time, "sleep", lambda s: None)
    out = tmp_path / "frame.svg"
    gd.export_frame(str(out), width=160, height=50, tracker=Tracker())
    assert calls[0] == "discover"
    assert calls.count("poll") == 2
    assert "example-model" in out.read_text()
