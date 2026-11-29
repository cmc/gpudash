"""Test suite for GPU monitoring - TDD approach"""
import pytest
from unittest.mock import patch, MagicMock
from gpudash import GPUMonitor


class TestGPUMonitor:
    """Behavior-focused tests for NVIDIA GPU monitoring"""
    
    def test_returns_none_when_no_gpu_found(self):
        """GPU monitor returns None when no GPUs are detected"""
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="")
            
            result = GPUMonitor.get_gpu_info()
            
            assert result is None
    
    def test_returns_list_of_gpu_dicts(self):
        """GPU monitor returns list of dictionaries with GPU metrics"""
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, 
                stdout="0, Tesla V100, 8192, 16384, 75, 65, 120.5\n"
            )
            
            result = GPUMonitor.get_gpu_info()
            
            assert isinstance(result, list)
            assert len(result) == 1
    
    def test_parses_gpu_index_correctly(self):
        """GPU index is parsed as string"""
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, 
                stdout="1, RTX 3080, 4096, 10240, 50, 70, 200.0\n"
            )
            
            result = GPUMonitor.get_gpu_info()
            
            assert result[0]['index'] == "1"
    
    def test_parses_utilization_percentage(self):
        """GPU utilization is parsed as integer percentage"""
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, 
                stdout="0, GTX 1080 Ti, 2048, 11264, 95, 80, 250.5\n"
            )
            
            result = GPUMonitor.get_gpu_info()
            
            assert result[0]['utilization'] == 95
    
    def test_parses_memory_values_as_integers(self):
        """GPU memory values are parsed as integers in MB"""
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, 
                stdout="0, RTX 4090, 8192, 24576, 30, 40, 350.0\n"
            )
            
            result = GPUMonitor.get_gpu_info()
            
            assert result[0]['memory_used'] == 8192
            assert result[0]['memory_total'] == 24576
    
    def test_returns_none_on_timeout(self):
        """GPU monitor returns None on subprocess timeout"""
        with patch('subprocess.run') as mock_run:
            from subprocess import TimeoutExpired
            mock_run.side_effect = TimeoutExpired(cmd='nvidia-smi', timeout=5)
            
            result = GPUMonitor.get_gpu_info()
            
            assert result is None
    
    def test_returns_none_on_file_not_found(self):
        """GPU monitor returns None when nvidia-smi not found"""
        with patch('subprocess.run') as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi")
            
            result = GPUMonitor.get_gpu_info()
            
            assert result is None
    
    def test_handles_multiple_gpus(self):
        """GPU monitor correctly parses multiple GPUs"""
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, 
                stdout="""0, Tesla V100, 8192, 16384, 75, 65, 120.5
1, Tesla V100, 4096, 16384, 50, 60, 100.0"""
            )
            
            result = GPUMonitor.get_gpu_info()
            
            assert len(result) == 2
            assert result[0]['index'] == "0"
            assert result[1]['index'] == "1"
    
    def test_calculates_memory_percentage(self):
        """GPU memory percentage can be calculated from parsed values"""
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0, 
                stdout="0, RTX 3090, 12288, 24576, 80, 70, 300.0\n"
            )
            
            result = GPUMonitor.get_gpu_info()
            mem_pct = (result[0]['memory_used'] / result[0]['memory_total']) * 100
            
            assert abs(mem_pct - 50.0) < 0.1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
