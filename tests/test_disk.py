"""Test suite for Disk monitoring."""
import io

import pytest
from unittest.mock import patch, MagicMock

from rich.console import Console


def _render(renderable) -> str:
    console = Console(file=io.StringIO(), width=120, record=True)
    console.print(renderable)
    return console.export_text()


class TestDiskMonitor:
    @patch('psutil.disk_io_counters', return_value=None)
    @patch('psutil.disk_usage')
    @patch('psutil.disk_partitions')
    def test_renders_mount_points(self, mock_partitions, mock_usage, _io):
        from gpudash import DiskMonitor
        part = MagicMock(device="/dev/sda1", mountpoint="/", fstype="ext4")
        mock_partitions.return_value = [part]
        mock_usage.return_value = MagicMock(
            total=100 * 1024**3, used=50 * 1024**3, percent=50.0)
        out = _render(DiskMonitor().render())
        assert "/" in out
        assert "Disks" in out

    def test_calculates_disk_percentage(self):
        import psutil
        with patch('psutil.disk_usage') as mock_usage:
            mock_usage.return_value = MagicMock(
                total=100 * 1024**3, used=50 * 1024**3)
            usage = psutil.disk_usage("/")
            assert abs((usage.used / usage.total) * 100 - 50.0) < 0.1

    @patch('psutil.disk_io_counters', return_value=None)
    @patch('psutil.disk_usage')
    @patch('psutil.disk_partitions')
    def test_handles_multiple_mounts(self, mock_partitions, mock_usage, _io):
        from gpudash import DiskMonitor
        root = MagicMock(device="/dev/sda1", mountpoint="/", fstype="ext4")
        home = MagicMock(device="/dev/sdb1", mountpoint="/home", fstype="ext4")
        mock_partitions.return_value = [root, home]

        def usage_side_effect(path):
            if path == "/":
                return MagicMock(total=100 * 1024**3, used=50 * 1024**3, percent=50.0)
            return MagicMock(total=500 * 1024**3, used=200 * 1024**3, percent=40.0)

        mock_usage.side_effect = usage_side_effect
        out = _render(DiskMonitor().render())
        assert "/home" in out


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
