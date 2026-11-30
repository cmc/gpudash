"""Board health on screen: throttle and PCIe errors on GPU cards, GPU power and Xid
count in the header, the Cooling panel, DIMM and NVMe temperatures."""
import io
from collections import namedtuple
from unittest.mock import MagicMock, patch

from rich.console import Console

import gpudash as gd

Temp = namedtuple("Temp", "label current high critical")
Part = namedtuple("Part", "device mountpoint fstype")


def _render(renderable, width=192) -> str:
    console = Console(file=io.StringIO(), width=width, record=True)
    console.print(renderable)
    return console.export_text()


GPU = {"index": "0", "name": "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
       "memory_used": 50000, "memory_total": 97000, "utilization": 90, "temperature": 70,
       "power": 290.0, "power_limit": 300.0, "uuid": "GPU-a"}


# ------------------------------------------------------------------ GPU cards

def test_card_title_drops_vendor_and_edition():
    out = _render(gd.GPUMonitor._render_card(GPU, {}, compact=True), 80)
    assert "RTX PRO 6000 Blackwell Max-Q" in out
    assert "NVIDIA RTX" not in out and "Workstation" not in out


def test_query_parses_bus_id_and_throttle_mask():
    row = ("0, GPU, 1, 2, 3, 40, 100.0, 300.0, 30, 2000, 5, 1300, P1, 4, 16, 4, 16, "
           "GPU-a, 00000000:01:00.0, 0x0000000000000004\n")
    with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout=row)):
        gpu = gd.GPUMonitor.get_gpu_info()[0]
    assert gpu["bus_id"] == "00000000:01:00.0"
    assert gpu["throttle"] == ["pwr cap"]


def test_query_falls_back_when_the_driver_rejects_new_fields():
    def run(cmd, **kw):
        if "clocks_event_reasons.active" in cmd[1]:
            return MagicMock(returncode=2, stdout="", stderr='Field "clocks_event_reasons.active" is not a valid field')
        return MagicMock(returncode=0, stdout="0, GPU, 1, 2, 3, 40, 100.0\n", stderr="")
    with patch("subprocess.run", side_effect=run):
        gpus = gd.GPUMonitor.get_gpu_info()
    assert gpus and gpus[0]["index"] == "0"


def test_card_shows_throttle_reason():
    out = _render(gd.GPUMonitor._render_card({**GPU, "throttle": ["pwr cap"]}, {}, compact=True), 80)
    assert "Throttle pwr cap" in out


def test_card_shows_no_throttle_as_none():
    out = _render(gd.GPUMonitor._render_card({**GPU, "throttle": []}, {}, compact=True), 80)
    assert "Throttle none" in out


def test_card_shows_pcie_error_counts():
    gpu = {**GPU, "aer": {"corr": 3, "nonfatal": 1, "fatal": 0}}
    out = _render(gd.GPUMonitor._render_card(gpu, {}, compact=True), 80)
    assert "PCIe err 3/1/0" in out


# --------------------------------------------------------------------- header

def test_header_shows_total_gpu_power_and_xids():
    out = _render(gd.render_header(gpu_power=(680.0, 1800.0), xids=0))
    assert "GPU 680/1800 W" in out
    assert "Xid 0" in out


def test_header_hides_what_it_does_not_know():
    out = _render(gd.render_header())
    assert "Xid" not in out and "GPU " not in out


def test_total_gpu_power_sums_cards():
    gpus = [{"power": 100.0, "power_limit": 300.0}, {"power": 50.5, "power_limit": 300.0},
            {"power": None}]
    assert gd.total_gpu_power(gpus) == (150.5, 600.0)
    assert gd.total_gpu_power([]) is None


# -------------------------------------------------------------- cooling panel

BOARD = {"fans": [("W_PUMP+", 3360), ("CPU_FAN", 960), ("VRME_HS_FAN", 0)],
         "slots": [("PCIE01", 29.0), ("PCIE04", 74.0)],
         "dimms": [("DIMMA1", 37.0), ("DIMMB1", 41.0)], "xids": 0}


def test_cooling_panel_lists_fans_and_slot_temperatures():
    out = _render(gd.render_cooling(BOARD), 64)
    for expected in ("Cooling", "W_PUMP+ 3360", "CPU 960", "PCIE04 74°"):
        assert expected in out, expected


def test_cooling_panel_flags_a_stopped_fan():
    out = _render(gd.render_cooling(BOARD), 64)
    assert "VRME_HS 0 stopped" in out    # "_FAN" is dropped under the Fans heading


def test_no_board_sensors_means_no_cooling_panel():
    assert gd.render_cooling({"fans": [], "slots": [], "dimms": [], "xids": None}) is None


# ------------------------------------------------------------ memory and disks

def test_memory_panel_shows_dimm_temperature_range():
    gib = 1024 ** 3
    with patch("psutil.virtual_memory", return_value=MagicMock(
            total=16 * gib, available=8 * gib, used=8 * gib, buffers=0, cached=0, percent=50.0)), \
         patch("psutil.swap_memory", return_value=MagicMock(total=0, used=0, percent=0.0)):
        out = _render(gd.MemoryMonitor.render(dimms=BOARD["dimms"]), 80)
    assert "DIMM 37-41°C" in out


def test_disks_show_one_row_per_device():
    parts = [Part("/dev/nvme1n1p1", "/data", "ext4"),
             Part("/dev/nvme1n1p1", "/var/lib/docker", "ext4"),
             Part("/dev/nvme0n1p2", "/boot", "ext4")]
    usage = MagicMock(total=100 * 1024**3, used=50 * 1024**3, percent=50.0)
    with patch("psutil.disk_partitions", return_value=parts), \
         patch("psutil.disk_usage", return_value=usage), \
         patch("psutil.disk_io_counters", return_value=None):
        out = _render(gd.DiskMonitor(read_sensors=lambda: {}).render(), 80)
    assert "/data" in out and "/boot" in out
    assert "/var/lib/docker" not in out


def test_disks_show_nvme_temperatures():
    sensors = {"nvme": [Temp("Composite", 33.85, 80, 85), Temp("Sensor 1", 33.85, None, None),
                        Temp("Composite", 30.85, 80, 85)]}
    with patch("psutil.disk_partitions", return_value=[]), \
         patch("psutil.disk_io_counters", return_value=None):
        out = _render(gd.DiskMonitor(read_sensors=lambda: sensors).render(), 80)
    assert "NVMe 34° 31°" in out


# -------------------------------------------------------------------- layout

class _Tracker:
    def snapshot(self):
        return []

    def labels(self):
        return {}


class _Board:
    def snapshot(self):
        return dict(BOARD)


def test_layout_has_a_cooling_panel_when_the_board_reports_sensors():
    dash = gd.Dashboard(tracker=_Tracker(), board=_Board())
    out = _render(dash._layout())
    assert "Cooling" in out and "W_PUMP+" in out
