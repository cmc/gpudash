# gpudash

A full-screen terminal dashboard for NVIDIA GPU boxes, built with
[`rich`](https://github.com/Textualize/rich). It answers one question at a
glance: what are my cards doing right now? The GPU section is the hero; CPU,
memory, disks and network sit underneath. Refreshes once per second.

![gpudash on a six-GPU box: GPU cards, the Jobs panel with two models, CPU, memory, disks and network](docs/screenshot.svg)

## What it shows

**NVIDIA GPUs** — one card per GPU: utilisation and VRAM bars with trend
sparklines, power draw against the limit, temperature, fan, memory-bus
utilisation, P-state, SM/mem clocks, free VRAM, PCIe link (current vs max), and
the top compute processes (PID, name, VRAM) holding each card. Each card also
shows why its clocks are held back (`pwr cap` in yellow; thermal or hardware
slowdown in red) and its PCIe AER error counts since boot, as
correctable/non-fatal/fatal. Cards that `nvidia-smi` cannot reach are shown as
an error card instead of disappearing. The header adds the total GPU power
against the summed limits and the number of NVIDIA Xid events this boot.

**Jobs** — one row per model holding GPUs, so the cards answer "what is this
box serving?" and not just "how busy is it?". For every GPU process gpudash
walks up to the inference server that started it and shows the model name,
engine, owning Docker container or systemd unit, the GPUs it spans and its
uptime. For servers it can talk to, it adds live numbers: requests running and
queued, prompt and generation tokens per second with a trend, time to first
token, KV-cache fill and errors. The GPU cards name the model instead of the
worker process. See [Jobs](#jobs) for what is supported.

**CPU** — per-thread load: labelled bars on machines with up to 32 threads, a
compact one-glyph-per-thread heatmap above that. Plus overall load, the load
average, and the CPU temperature with a short trend (yellow from 80 °C, red
from 90 °C) and the board's VRM temperatures when it reports them.

**Memory** — RAM and swap bars, available / cache / buffers, and the DIMM
temperature range when the board's BMC reports it.

**Disks** — one row per device with a usage bar (a filesystem mounted in
several places is listed once), live read/write throughput, and NVMe
temperatures.

**Cooling** — fan and pump speeds and PCIe slot temperatures from the board's
BMC through `ipmitool sdr`, read every 10 seconds. A fan reading 0 RPM is
flagged as stopped. The panel only appears when the BMC answers.

**Network** — live down/up rates, session totals, and the interfaces in use.

Every value is green / yellow / red by pressure, so a hot card or a full disk is
visible from across the room.

## Requirements

- Python 3.10+
- `rich` and `psutil`
- `nvidia-smi` in `PATH` for the GPU panel; without it the panel says
  "no NVIDIA GPUs detected" and the rest still works
- Linux, macOS, or any Unix with a real terminal. The GPU panel is NVIDIA-only.
- Optional: `ipmitool` and a BMC for the Cooling panel and DIMM temperatures,
  and `journalctl` for the Xid count. The Xid search runs once a minute
  because it scans this boot's kernel log.
  - `ipmitool sdr` needs root, so gpudash runs it through `sudo -n`. Without
    full passwordless sudo, one narrow rule is enough (in
    `/etc/sudoers.d/gpudash`, mode 440, replace `USER`):

    ```
    USER ALL=(root) NOPASSWD: /usr/bin/ipmitool sdr
    ```

  - The kernel log is read without sudo when the user can see it (members of
    `adm` or `systemd-journal`), and through `sudo -n` otherwise.
  - Whatever cannot be read is left out; the rest of the dashboard works.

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

The process re-execs itself when `gpudash.py` or `gpujobs.py` changes on disk,
so a console left running picks up a `git pull` by itself.

### Screenshot / CI export

```sh
gpudash --export docs/screenshot.svg --width 170 --height 52
```

That polls the real monitors, fills the sparkline history, and writes one frame
as SVG with `rich`'s exporter. `GPUDASH_HOST` overrides the hostname printed in
the header, which is useful when a screenshot should not show the real machine
name.

## Jobs

Nothing to configure: jobs are discovered from the processes on the GPUs.

| Engine | Recognised by | Model name from | Live stats from |
| --- | --- | --- | --- |
| vLLM | `vllm serve …` or `python -m vllm.entrypoints.openai.api_server` | `--served-model-name`, else the model argument | `/metrics` (on by default) |
| llama.cpp | `llama-server …` | `--alias`, else the model file name | `/metrics` (start the server with `--metrics`) and `/slots` |
| anything else | — | the script or binary name | — |

Stats are read from `http://127.0.0.1:<port>` every 3 seconds on a background
thread with a 1 second timeout, so a slow or stopped server shows `no stats`
and never stalls the screen. The port comes from the server's `--port` flag; a
container that publishes it under a different host port shows `no stats`.
Container names need the `docker` CLI to be usable by the user running gpudash;
without it the row shows a short container id.

Columns that an engine does not report stay `—`: llama.cpp has no time to first
token, KV-cache fill or error counter.

## Start it at boot

For a box with a monitor attached, three pieces make the dashboard come up on
the physical console by itself:

1. **Autologin on tty1.** Create
   `/etc/systemd/system/getty@tty1.service.d/autologin.conf` (replace `USER`):

   ```ini
   [Service]
   ExecStart=
   ExecStart=-/usr/sbin/agetty --autologin USER --noreset --noclear - ${TERM}
   ```

   then `sudo systemctl daemon-reload`.

2. **`auto-start.sh` from `~/.bashrc`.** Put this at the end:

   ```sh
   [ -f "$HOME/gpudash/auto-start.sh" ] && source "$HOME/gpudash/auto-start.sh"
   ```

   It hands tty1 to the dashboard and does nothing over SSH, in a GUI terminal,
   or on tty2–tty6, so remote sessions and the other consoles stay normal
   shells.

3. **Optional: a full-resolution console with kmscon.** On some server boards
   (a BMC's ASPEED VGA output, for instance) the monitor sends no EDID, so the
   kernel console is stuck at 1024x768. When gpudash starts on a bare virtual
   console and [kmscon](https://github.com/kmscon/kmscon) is installed, it
   re-runs itself inside kmscon at the configured mode. This needs passwordless
   `sudo` for `kmscon` and `tee`. kmscon restarts the dashboard when it exits,
   so `q` brings it straight back; if kmscon is missing or fails, the dashboard
   runs on the plain console.

## Configuration

Everything works without configuration. Machine-specific settings go in
`~/.config/gpudash/env` (see [`config.env.example`](config.env.example)), which
`auto-start.sh` reads on tty1, or in the environment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPUDASH_KMSCON_MODE` | `1920x1200` | Display mode requested from kmscon |
| `GPUDASH_KMSCON_FONT_SIZE` | `12` | kmscon font size |
| `GPUDASH_NO_KMSCON` | unset | `1` keeps the kernel console as it is |
| `GPUDASH_HOST` | hostname | Name shown in the header |
| `GPUDASH_NO_RELOAD` | unset | `1` disables the re-exec on source change |
| `GPUDASH_ENV_FILE` | `~/.config/gpudash/env` | Where the settings file lives |
| `STRESS_IMAGE` | `vllm/vllm-openai:latest` | Image for `tools/run_gpu_stress.sh` |

## GPU health logger

`tools/gpu_health_logger.py` is a small companion service for intermittent
faults. It watches the kernel log for `Xid`, PCIe AER, "fell off the bus" and
similar messages, and every 20 s writes a per-GPU status row, so a crash can be
correlated with what the cards were doing just before:

- `/var/log/gpu-health/events.log` — noteworthy kernel messages, timestamped
- `/var/log/gpu-health/status.csv` — periodic util / VRAM / temp / power /
  P-state / PCIe / throttle / ECC snapshot

```sh
# from the clone; the sed points the unit at this checkout
sed "s#/opt/gpudash#$PWD#" systemd/gpudash-health-logger.service \
  | sudo tee /etc/systemd/system/gpudash-health-logger.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now gpudash-health-logger
```

It runs as root, because it reads the kernel log. Override the log directory
with `GPU_HEALTH_DIR` and the interval with `GPU_HEALTH_INTERVAL`.

## Stress test

`tools/gpu_stress.py` shakes out intermittent GPU and PCIe faults on one card:
large bf16 matmuls checked bit for bit against a reference, pinned
host↔device copies verified byte for byte on their own CUDA stream, and, in
the `heavy` profile, a VRAM fill whose checksums are re-verified every
iteration. It exits non-zero on any mismatch.

`tools/run_gpu_stress.sh <gpu_index> [minutes]` runs it in a container that
sees only that GPU (the card must be free). Run it next to the health logger so
a kernel Xid or AER during the run is captured with timing.

## Tests

```sh
python3 -m pytest -q
```

The suite covers the `nvidia-smi` parsers (including failure and partial
output), job discovery and the vLLM and llama.cpp metrics parsers against
captured output, each panel's rendering, the kmscon relaunch logic, and a smoke
test of the full layout.

## License

MIT — see [LICENSE](LICENSE).
