"""Monitor classes can be instantiated and render without error."""
import io

from rich.console import Console
from rich.panel import Panel


def _render(renderable) -> str:
    console = Console(file=io.StringIO(), width=120, record=True)
    console.print(renderable)
    return console.export_text()


def test_cpu_monitor_renders_panel():
    from gpudash import CPUMonitor
    panel = CPUMonitor().render()
    assert isinstance(panel, Panel)
    assert "CPU" in _render(panel)


def test_memory_monitor_renders_panel():
    from gpudash import MemoryMonitor
    panel = MemoryMonitor.render()
    assert isinstance(panel, Panel)
    assert "Memory" in _render(panel)


def test_disk_monitor_renders_panel():
    from gpudash import DiskMonitor
    panel = DiskMonitor().render()
    assert isinstance(panel, Panel)
    assert "Disks" in _render(panel)


def test_network_monitor_renders_panel():
    from gpudash import NetworkMonitor
    panel = NetworkMonitor().render()
    assert isinstance(panel, Panel)
    assert "Network" in _render(panel)


def test_gpu_monitor_renders_panel():
    from gpudash import GPUMonitor
    panel = GPUMonitor.render()
    assert isinstance(panel, Panel)
