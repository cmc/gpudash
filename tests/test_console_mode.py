"""Relaunching the dashboard inside kmscon so the physical console runs at full resolution."""
from unittest.mock import MagicMock

import gpudash as gm


def _which(installed):
    return lambda name: f"/usr/bin/{name}" if name in installed else None


def test_console_vt_accepts_only_virtual_consoles():
    assert gm.console_vt("/dev/tty1") == "tty1"
    assert gm.console_vt("/dev/tty6") == "tty6"
    assert gm.console_vt("/dev/pts/3") is None
    assert gm.console_vt("/dev/ttyS0") is None
    assert gm.console_vt(None) is None


def test_kmscon_command_sets_mode_and_drops_to_user():
    cmd = gm.kmscon_command("tty1", user="ops", home="/home/ops",
                            python="/usr/bin/python3", script="/x/gpudash.py",
                            kmscon="/usr/bin/kmscon", runuser="/usr/sbin/runuser")
    assert cmd[:3] == ["sudo", "-n", "/usr/bin/kmscon"]
    assert "--vt=tty1" in cmd
    assert "--no-use-original-mode" in cmd
    assert cmd[cmd.index("--mode") + 1] == gm.KMSCON_MODE
    child = cmd[cmd.index("--") + 1:]
    assert child[:4] == ["/usr/sbin/runuser", "-u", "ops", "--"]
    assert f"{gm.KMSCON_ENV_FLAG}=1" in child
    assert "HOME=/home/ops" in child
    path = next(arg for arg in child if arg.startswith("PATH="))
    assert "/usr/bin" in path.split("=", 1)[1].split(":")
    assert child[-2:] == ["/usr/bin/python3", "/x/gpudash.py"]


def _connector(root, name, status, modes):
    path = root / name
    path.mkdir()
    (path / "status").write_text(status + "\n")
    (path / "modes").write_text("".join(m + "\n" for m in modes))
    return path


def test_reprobe_asks_connected_output_missing_the_mode(tmp_path):
    dp = _connector(tmp_path, "card0-DP-25", "connected", ["1024x768", "800x600"])
    probed = []

    def write(path, value):
        probed.append((path, value))
        (dp / "modes").write_text("1024x768\n1920x1200\n")

    assert gm.ensure_mode_listed("1920x1200", drm_root=str(tmp_path), write=write,
                                 sleep=lambda s: None) is True
    assert probed == [(str(dp / "status"), "detect")]


def test_reprobe_skips_outputs_that_already_list_the_mode(tmp_path):
    _connector(tmp_path, "card0-DP-25", "connected", ["1024x768", "1920x1200"])
    _connector(tmp_path, "card1-DP-1", "disconnected", [])
    write = MagicMock()
    assert gm.ensure_mode_listed("1920x1200", drm_root=str(tmp_path), write=write,
                                 sleep=lambda s: None) is True
    write.assert_not_called()


def test_reprobe_gives_up_when_the_mode_never_appears(tmp_path):
    _connector(tmp_path, "card0-DP-25", "connected", ["1024x768"])
    assert gm.ensure_mode_listed("1920x1200", drm_root=str(tmp_path),
                                 write=lambda p, v: None, sleep=lambda s: None) is False


def test_relaunch_reprobes_before_starting_kmscon():
    calls = []
    run = MagicMock(side_effect=lambda cmd: calls.append("kmscon") or MagicMock(returncode=0))
    gm.relaunch_under_kmscon(env={"USER": "ops", "HOME": "/home/ops"}, ttyname="/dev/tty1",
                             run=run, which=_which({"kmscon", "runuser", "sudo"}),
                             prepare=lambda: calls.append("reprobe"))
    assert calls == ["reprobe", "kmscon"]


def test_relaunch_runs_kmscon_on_a_bare_console():
    run = MagicMock(return_value=MagicMock(returncode=0))
    ran = gm.relaunch_under_kmscon(env={"USER": "ops", "HOME": "/home/ops"},
                                   ttyname="/dev/tty1", run=run,
                                   which=_which({"kmscon", "runuser", "sudo"}),
                                   prepare=lambda: None)
    assert ran is True
    cmd = run.call_args[0][0]
    assert "--vt=tty1" in cmd


def test_relaunch_falls_back_when_kmscon_fails():
    run = MagicMock(return_value=MagicMock(returncode=1))
    ran = gm.relaunch_under_kmscon(env={"USER": "ops", "HOME": "/home/ops"},
                                   ttyname="/dev/tty1", run=run,
                                   which=_which({"kmscon", "runuser", "sudo"}),
                                   prepare=lambda: None)
    assert ran is False


def test_relaunch_skipped_inside_kmscon():
    run = MagicMock()
    ran = gm.relaunch_under_kmscon(env={gm.KMSCON_ENV_FLAG: "1"}, ttyname="/dev/tty1",
                                   run=run, which=_which({"kmscon", "runuser", "sudo"}))
    assert ran is False
    run.assert_not_called()


def test_relaunch_skipped_over_ssh_terminal():
    run = MagicMock()
    ran = gm.relaunch_under_kmscon(env={}, ttyname="/dev/pts/2", run=run,
                                   which=_which({"kmscon", "runuser", "sudo"}))
    assert ran is False
    run.assert_not_called()


def test_relaunch_skipped_without_kmscon_installed():
    run = MagicMock()
    ran = gm.relaunch_under_kmscon(env={}, ttyname="/dev/tty1", run=run,
                                   which=_which({"runuser", "sudo"}))
    assert ran is False
    run.assert_not_called()


def test_key_listener_stops_when_terminal_goes_away(monkeypatch):
    """A closed terminal reads as end of input; the dashboard must stop, not spin."""
    import threading
    stdin = MagicMock()
    stdin.isatty.return_value = True
    stdin.read.return_value = ""
    monkeypatch.setattr(gm.sys, "stdin", stdin)
    monkeypatch.setattr(gm.select, "select", lambda r, w, x, t: (r, [], []))
    stop = threading.Event()
    worker = threading.Thread(target=gm._key_listener, args=(stop,), daemon=True)
    worker.start()
    worker.join(timeout=1)
    assert stop.is_set()


def test_relaunch_skipped_when_disabled():
    run = MagicMock()
    ran = gm.relaunch_under_kmscon(env={gm.KMSCON_OPT_OUT: "1"}, ttyname="/dev/tty1",
                                   run=run, which=_which({"kmscon", "runuser", "sudo"}))
    assert ran is False
    run.assert_not_called()


def test_console_settings_default_to_the_documented_mode():
    assert gm.kmscon_settings({}) == ("1920x1200", 12)


def test_console_settings_come_from_the_environment():
    env = {"GPUDASH_KMSCON_MODE": "1280x1024", "GPUDASH_KMSCON_FONT_SIZE": "16"}
    assert gm.kmscon_settings(env) == ("1280x1024", 16)


def test_a_bad_font_size_falls_back_to_the_default():
    assert gm.kmscon_settings({"GPUDASH_KMSCON_FONT_SIZE": "huge"}) == ("1920x1200", 12)


def test_empty_settings_count_as_unset():
    env = {"GPUDASH_KMSCON_MODE": "", "GPUDASH_KMSCON_FONT_SIZE": ""}
    assert gm.kmscon_settings(env) == ("1920x1200", 12)
