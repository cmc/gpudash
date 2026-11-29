"""Integration tests - behavior-focused end-to-end checks."""
import io

from unittest.mock import patch, MagicMock

from rich.console import Console


def _render(renderable) -> str:
    console = Console(file=io.StringIO(), width=160, record=True)
    console.print(renderable)
    return console.export_text()


@patch('subprocess.run')
def test_gpu_monitor_full_flow(mock_run):
    """GPU monitor parses real nvidia-smi csv output correctly."""
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="0, NVIDIA A100, 20480, 40960, 85, 70, 350.5\n"
               "1, NVIDIA A100, 15360, 40960, 60, 68, 280.0",
    )
    from gpudash import GPUMonitor

    gpus = GPUMonitor.get_gpu_info()

    assert len(gpus) == 2
    assert gpus[0]['index'] == '0'
    assert gpus[0]['name'] == 'NVIDIA A100'
    assert gpus[0]['memory_used'] == 20480
    assert gpus[0]['utilization'] == 85
    assert gpus[0]['temperature'] == 70
    assert gpus[1]['index'] == '1'
    assert gpus[1]['memory_used'] == 15360
    assert gpus[1]['utilization'] == 60


@patch('subprocess.run')
def test_gpu_panel_renders_with_data(mock_run):
    """The GPU panel renders card content from parsed data."""
    mock_run.return_value = MagicMock(
        returncode=0,
        stdout="0, NVIDIA H100 PCIe, 15360, 81920, 42, 55, 120.0, 350.0, 30, 1500, 10\n",
    )
    from gpudash import GPUMonitor
    out = _render(GPUMonitor.render())
    assert "H100" in out


def test_memory_monitor_update():
    from gpudash import MemoryMonitor
    gib = 1024 ** 3
    with patch('psutil.virtual_memory') as vm, patch('psutil.swap_memory') as sw:
        vm.return_value = MagicMock(total=32 * gib, available=28 * gib,
                                    used=4 * gib, buffers=1 * gib,
                                    cached=2 * gib, percent=12.5)
        sw.return_value = MagicMock(total=8 * gib, used=0, percent=0.0)
        MemoryMonitor.render()  # should not raise


def test_disk_monitor_handles_real_mounts():
    from gpudash import DiskMonitor

    def usage_side_effect(path):
        if path == '/':
            return MagicMock(total=500 * 1024**3, used=200 * 1024**3, percent=40.0)
        return MagicMock(total=1000 * 1024**3, used=400 * 1024**3, percent=40.0)

    with patch('psutil.disk_partitions') as parts, \
         patch('psutil.disk_usage', side_effect=usage_side_effect), \
         patch('psutil.disk_io_counters', return_value=None):
        parts.return_value = [
            MagicMock(device='/dev/sda1', mountpoint='/', fstype='ext4'),
            MagicMock(device='/dev/sdb1', mountpoint='/home', fstype='ext4'),
        ]
        DiskMonitor().render()  # should not raise


def test_all_monitor_types_instantiate():
    from gpudash import (CPUMonitor, MemoryMonitor, DiskMonitor,
                                 NetworkMonitor, GPUMonitor)
    assert CPUMonitor() is not None
    assert DiskMonitor() is not None
    assert NetworkMonitor() is not None
    assert MemoryMonitor.render is not None
    assert GPUMonitor.get_gpu_info is not None
