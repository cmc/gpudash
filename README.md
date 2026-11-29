# gpudash

A full-screen terminal dashboard for NVIDIA GPU boxes, built with
[`rich`](https://github.com/Textualize/rich). It answers one question at a
glance: what are my cards doing right now? The GPU section is the hero; CPU,
memory, disks and network sit underneath. Refreshes once per second.

![gpudash on a six-GPU inference box](docs/screenshot.svg)

## What it shows

**NVIDIA GPUs** — one card per GPU: utilisation and VRAM bars with trend
sparklines, power draw against the limit, temperature, fan, memory-bus
utilisation, P-state, SM/mem clocks, free VRAM, PCIe link (current vs max), and
the top compute processes (PID, name, VRAM) holding each card. Cards that
`nvidia-smi` cannot reach are shown as an error card instead of disappearing.

**CPU** — per-thread load: labelled bars on machines with up to 32 threads, a
compact one-glyph-per-thread heatmap above that. Plus overall load and the load
average.

**Memory** — RAM and swap bars, available / cache / buffers.

**Disks** — every mount with a usage bar and live read/write throughput.

**Network** — live down/up rates, session totals, and the interfaces in use.

Every value is green / yellow / red by pressure, so a hot card or a full disk is
visible from across the room.

## Requirements

- Python 3.10+
- `rich` and `psutil`
- `nvidia-smi` in `PATH` for the GPU panel; without it the panel says
  "no NVIDIA GPUs detected" and the rest still works
- Linux, macOS, or any Unix with a real terminal. The GPU panel is NVIDIA-only.

## Install

```sh
pipx install .
# or
python3 -m pip install --user .
```

That gives you the `gpudash` command. Running from a clone works too, without installing the package:

```sh
python3 -m pip install -r requirements.txt
./gpudash.py
```

## Run

It must own a real terminal (TTY) — the physical console, or an SSH session with
a PTY. That is how it sizes itself and reads keys.

```sh
gpudash
```

| Key | Action |
| --- | --- |
| `q` | quit |
| `Ctrl-C` | quit |
| `SIGTERM` | quits cleanly (`kill <pid>`) |

The process re-execs itself when `gpudash.py` changes on disk, so a console left
running always comes back with the latest deployed code.

### Screenshot / CI export

```sh
gpudash --export docs/screenshot.svg --width 160 --height 46
```

That polls the real monitors, fills the sparkline history, and writes one frame
as SVG with `rich`'s exporter. `GPUDASH_HOST` overrides the hostname printed in
the header, which is useful when a screenshot should not show the real machine
name.

## Start it on the console

`auto-start.sh` takes over tty1–tty6 after login and does nothing over SSH or in
a GUI terminal. Put this at the end of `~/.bashrc`:

```sh
[ -f "$HOME/gpudash/auto-start.sh" ] && source "$HOME/gpudash/auto-start.sh"
```

## GPU health logger

`tools/gpu_health_logger.py` is a small companion service for intermittent
faults. It watches the kernel log for `Xid`, PCIe AER, "fell off the bus" and
similar messages, and every 20 s writes a per-GPU status row, so a crash can be
correlated with what the cards were doing just before:

- `/var/log/gpu-health/events.log` — noteworthy kernel messages, timestamped
- `/var/log/gpu-health/status.csv` — periodic util / VRAM / temp / power /
  P-state / PCIe / throttle / ECC snapshot

```sh
sudo cp systemd/gpudash-health-logger.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now gpudash-health-logger
```

The unit uses systemd's `%h` for the home directory, so it works for any user;
edit `ExecStart` if the clone lives somewhere else. Override the paths with
`GPU_HEALTH_DIR` and the interval with `GPU_HEALTH_INTERVAL`.

## Load generator

`tools/gpu_stress.py` (and `tools/run_gpu_stress.sh`) put a controllable load
on the cards so you can watch gpudash react — useful for checking fan curves
and for reproducing a thermal event.

## Tests

```sh
python3 -m pytest -q
```

The suite covers the `nvidia-smi` parsers (including failure and partial
output), each panel's rendering, and a smoke test of the full layout.

## License

MIT — see [LICENSE](LICENSE).
