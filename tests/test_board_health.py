"""Board sensors (IPMI), GPU throttle reasons, PCIe errors and Xid counts."""
import os

import boardhealth as bh

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def _sdr() -> str:
    with open(os.path.join(FIXTURES, "ipmitool_sdr_wrx90.txt"), encoding="utf-8") as fh:
        return fh.read()


# -- IPMI ---------------------------------------------------------------------

def test_parse_sdr_keeps_fans_with_a_reading():
    board = bh.parse_sdr(_sdr())
    fans = dict(board["fans"])
    assert fans["W_PUMP+"] > 0
    assert "CPU_FAN" in fans
    assert "CHA_FAN2" not in fans          # "disabled", status ns


def test_parse_sdr_reports_a_stopped_fan_as_zero():
    board = bh.parse_sdr("VRME_HS_FAN      | 0 RPM             | ok\n")
    assert board["fans"] == [("VRME_HS_FAN", 0)]


def test_parse_sdr_splits_slot_and_dimm_temperatures():
    board = bh.parse_sdr(_sdr())
    slots = dict(board["slots"])
    assert "PCIE01" in slots and "PCIE06" not in slots   # PCIE06 has no reading
    assert all(name.startswith("DIMM") for name, _ in board["dimms"])
    assert len(board["dimms"]) == 8


def test_parse_sdr_ignores_garbage():
    assert bh.parse_sdr("not a table\n\n") == {"fans": [], "slots": [], "dimms": []}


# -- throttle reasons ---------------------------------------------------------

def test_throttle_names_power_cap():
    assert bh.throttle_reasons("0x0000000000000004") == ["pwr cap"]


def test_throttle_idle_is_not_a_throttle():
    assert bh.throttle_reasons("0x0000000000000001") == []


def test_throttle_thermal_and_brake():
    assert bh.throttle_reasons("0x00000000000000C8") == ["HW slow", "HW therm", "pwr brake"]


def test_throttle_unreadable():
    assert bh.throttle_reasons("[N/A]") is None
    assert bh.throttle_reasons(None) is None


def test_throttle_is_hot_only_for_thermal_or_hardware():
    assert bh.throttle_is_serious(["pwr cap"]) is False
    assert bh.throttle_is_serious(["SW therm"]) is True


# -- PCIe AER -----------------------------------------------------------------

def test_sysfs_bdf_from_nvidia_smi_bus_id():
    assert bh.sysfs_bdf("00000000:01:00.0") == "0000:01:00.0"
    assert bh.sysfs_bdf("0000:C1:00.0") == "0000:c1:00.0"
    assert bh.sysfs_bdf(None) is None


def test_aer_counts_sum_totals(tmp_path):
    dev = tmp_path / "0000:01:00.0"
    dev.mkdir()
    (dev / "aer_dev_correctable").write_text("RxErr 2\nBadTLP 1\nTOTAL_ERR_COR 3\n")
    (dev / "aer_dev_nonfatal").write_text("CmpltTO 1\nTOTAL_ERR_NONFATAL 1\n")
    (dev / "aer_dev_fatal").write_text("MalfTLP 0\nTOTAL_ERR_FATAL 0\n")
    assert bh.aer_counts("0000:01:00.0", root=str(tmp_path)) == {
        "corr": 3, "nonfatal": 1, "fatal": 0}


def test_aer_counts_missing_device(tmp_path):
    assert bh.aer_counts("0000:01:00.0", root=str(tmp_path)) is None


# -- Xid ----------------------------------------------------------------------

def test_count_xids():
    log = ("NVRM: Xid (PCI:0000:11:00): 79, pid=0, GPU has fallen off the bus.\n"
           "something else\n"
           "NVRM: Xid (PCI:0000:01:00): 13, pid=123, Graphics Exception\n")
    assert bh.count_xids(log) == 2


def _completed(code, out=""):
    import subprocess
    return subprocess.CompletedProcess([], code, stdout=out, stderr="")


def test_kernel_log_with_no_xid_matches_counts_as_zero():
    # journalctl --grep exits 1 when nothing matches.
    log = bh._read_kernel_log(run=lambda cmd, **kw: _completed(1))
    assert log == ""


def test_kernel_log_unreadable_is_none():
    assert bh._read_kernel_log(run=lambda cmd, **kw: _completed(4)) is None


class _Journal:
    """A fake ``run``: what an unprivileged user sees, and what sudo sees."""

    def __init__(self, visible_without_sudo, xid_lines="", probe_error=None):
        self.visible = visible_without_sudo
        self.xid_lines = xid_lines
        self.probe_error = probe_error
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        via_sudo = cmd[:2] == ["sudo", "-n"]
        is_probe = "--grep" not in cmd
        if is_probe:
            if self.probe_error:
                raise self.probe_error
            return _completed(0, "kernel: Linux version 6.x\n" if self.visible else "")
        if not via_sudo and not self.visible:
            return _completed(1)  # silently nothing: looks exactly like "no Xid"
        return _completed(0 if self.xid_lines else 1, self.xid_lines)


def test_kernel_log_is_read_without_sudo_when_the_user_can_see_it(monkeypatch):
    monkeypatch.setattr(bh.os, "geteuid", lambda: 1000)
    run = _Journal(visible_without_sudo=True, xid_lines="NVRM: Xid (PCI:0000:01:00): 79\n")
    assert bh.count_xids(bh._read_kernel_log(run=run)) == 1
    assert not any(cmd[0] == "sudo" for cmd in run.calls)


def test_kernel_log_falls_back_to_sudo_when_the_user_sees_nothing(monkeypatch):
    """Without journal access the plain read is silently empty, which must not
    be reported as zero Xid events."""
    monkeypatch.setattr(bh.os, "geteuid", lambda: 1000)
    run = _Journal(visible_without_sudo=False, xid_lines="NVRM: Xid (PCI:0000:01:00): 79\n")
    assert bh.count_xids(bh._read_kernel_log(run=run)) == 1
    assert run.calls[-1][:3] == ["sudo", "-n", "journalctl"]


def test_kernel_log_falls_back_to_sudo_when_the_probe_fails(monkeypatch):
    monkeypatch.setattr(bh.os, "geteuid", lambda: 1000)
    run = _Journal(visible_without_sudo=True, probe_error=OSError("no journalctl"))
    bh._read_kernel_log(run=run)
    assert run.calls[-1][:2] == ["sudo", "-n"]


def test_root_reads_the_kernel_log_directly(monkeypatch):
    monkeypatch.setattr(bh.os, "geteuid", lambda: 0)
    run = _Journal(visible_without_sudo=True)
    assert bh._read_kernel_log(run=run) == ""
    assert run.calls == [["journalctl", "-k", "-b", "--no-pager", "-o", "cat",
                          "--grep", "NVRM: Xid"]]


# -- poller -------------------------------------------------------------------

def test_poller_refresh_collects_board_and_xids():
    poller = bh.BoardPoller(read_sdr=lambda: "CPU_FAN | 960 RPM | ok\n",
                            read_kernel_log=lambda: "NVRM: Xid (PCI:0000:11:00): 79\n")
    poller.refresh()
    snap = poller.snapshot()
    assert snap["fans"] == [("CPU_FAN", 960)]
    assert snap["xids"] == 1


def test_poller_keeps_the_last_xid_count_between_log_reads():
    logs = iter(["NVRM: Xid a\nNVRM: Xid b\n"])
    poller = bh.BoardPoller(read_sdr=lambda: "", read_kernel_log=lambda: next(logs))
    poller.refresh()
    poller.refresh(xids=False)
    assert poller.snapshot()["xids"] == 2


def test_poller_without_sources_is_empty():
    poller = bh.BoardPoller(read_sdr=lambda: None, read_kernel_log=lambda: None)
    poller.refresh()
    snap = poller.snapshot()
    assert snap["fans"] == [] and snap["xids"] is None


def test_poller_survives_a_failing_source():
    def boom():
        raise OSError("ipmi gone")
    poller = bh.BoardPoller(read_sdr=boom, read_kernel_log=lambda: "")
    poller.refresh()
    assert poller.snapshot()["xids"] == 0
