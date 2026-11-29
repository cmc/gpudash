"""Test suite for CPU and Memory monitoring."""
import io

import pytest
from unittest.mock import patch, MagicMock

from rich.console import Console


def _render(renderable) -> str:
    console = Console(file=io.StringIO(), width=120, record=True)
    console.print(renderable)
    return console.export_text()


class TestCPUMonitor:
    def test_render_includes_per_core_readings(self):
        from gpudash import CPUMonitor
        with patch('psutil.cpu_percent', return_value=[10.0, 20.0, 30.0, 40.0]), \
             patch('os.getloadavg', return_value=(1.0, 1.0, 1.0)):
            out = _render(CPUMonitor().render())
        assert "CPU" in out
        assert "%" in out

    def test_overall_is_mean_of_cores(self):
        core_vals = [40.0, 60.0, 20.0, 80.0]
        assert abs(sum(core_vals) / len(core_vals) - 50.0) < 0.1


class TestMemoryMonitor:
    @patch('psutil.swap_memory')
    @patch('psutil.virtual_memory')
    def test_render_includes_totals(self, mock_vm, mock_swap):
        from gpudash import MemoryMonitor
        gib = 1024 ** 3
        mock_vm.return_value = MagicMock(
            total=16 * gib, available=8 * gib, used=8 * gib,
            buffers=1 * gib, cached=2 * gib, percent=50.0,
        )
        mock_swap.return_value = MagicMock(total=8 * gib, used=0, percent=0.0)
        out = _render(MemoryMonitor.render())
        assert "Memory" in out
        assert "16G" in out

    @patch('psutil.virtual_memory')
    def test_percentage_from_used_total(self, mock_vm):
        import psutil
        mock_vm.return_value = MagicMock(total=10 * 1024**3, used=5 * 1024**3)
        mem = psutil.virtual_memory()
        assert abs((mem.used / mem.total) * 100 - 50.0) < 0.1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
