"""
Unit tests for hardware utilities.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from flux2_lora.utils.hardware_utils import (
    GPUInfo,
    SystemInfo,
    HardwareManager,
    hardware_manager,
)


class TestGPUInfo:
    """Test GPUInfo dataclass."""

    def test_gpu_info_creation(self):
        """Test creating GPUInfo object."""
        gpu = GPUInfo(
            id=0,
            name="NVIDIA RTX 4090",
            memory_total=24576,  # 24GB in MB
            memory_free=16384,   # 16GB free
            memory_used=8192,    # 8GB used
            utilization=75.0,
            temperature=65.0,
            power_usage=350.0
        )
        
        assert gpu.id == 0
        assert gpu.name == "NVIDIA RTX 4090"
        assert gpu.memory_total == 24576
        assert gpu.memory_free == 16384
        assert gpu.memory_used == 8192
        assert gpu.utilization == 75.0
        assert gpu.temperature == 65.0
        assert gpu.power_usage == 350.0
        assert gpu.is_available is True


class TestSystemInfo:
    """Test SystemInfo dataclass."""

    def test_system_info_creation(self):
        """Test creating SystemInfo object."""
        gpu = GPUInfo(id=0, name="Test GPU", memory_total=1000, memory_free=500, memory_used=500, utilization=50.0)
        
        system = SystemInfo(
            platform="Linux",
            cpu_count=16,
            memory_total=64,
            memory_available=32,
            gpus=[gpu],
            cuda_available=True,
            cuda_version="12.1",
            torch_version="2.1.0"
        )
        
        assert system.platform == "Linux"
        assert system.cpu_count == 16
        assert system.memory_total == 64
        assert system.memory_available == 32
        assert len(system.gpus) == 1
        assert system.cuda_available is True
        assert system.cuda_version == "12.1"
        assert system.torch_version == "2.1.0"


class TestHardwareManager:
    """Test HardwareManager class."""

    def test_get_system_info_no_cuda(self, mock_no_cuda):
        """Test getting system info without CUDA."""
        manager = HardwareManager()
        info = manager.get_system_info()
        
        assert isinstance(info, SystemInfo)
        assert info.cuda_available is False
        assert len(info.gpus) == 0

    @patch('torch.cuda.is_available')
    @patch('torch.cuda.device_count')
    @patch('torch.cuda.get_device_properties')
    @patch('torch.cuda.memory_allocated')
    @patch('torch.cuda.memory_reserved')
    def test_get_gpu_info_with_cuda(
        self,
        mock_memory_reserved,
        mock_memory_allocated,
        mock_props,
        mock_device_count,
        mock_cuda_available
    ):
        """Test getting GPU info with CUDA available."""
        # Setup mocks
        mock_cuda_available.return_value = True
        mock_device_count.return_value = 2
        mock_memory_allocated.return_value = 1024**3  # 1GB
        mock_memory_reserved.return_value = 2 * 1024**3  # 2GB
        
        mock_gpu_props = Mock(
            name="NVIDIA RTX 4090",
            total_memory=24 * 1024**3  # 24GB
        )
        mock_props.return_value = mock_gpu_props
        
        manager = HardwareManager()
        gpu_list = manager.get_gpu_info()
        
        assert len(gpu_list) == 2
        assert gpu_list[0].name == "NVIDIA RTX 4090"
        assert gpu_list[0].memory_total == 24 * 1024**3 // (1024**2)  # 24GB in MB
        assert gpu_list[0].memory_used == 1024**3 // (1024**2)  # 1GB in MB

    @patch('subprocess.run')
    def test_get_nvidia_smi_info(self, mock_subprocess_run):
        """Test getting info from nvidia-smi."""
        # Mock successful nvidia-smi call
        mock_subprocess_run.return_value = Mock(
            returncode=0,
            stdout="75.0, 65.0, 350.0"
        )
        
        manager = HardwareManager()
        smi_info = manager._get_nvidia_smi_info(0)
        
        assert smi_info["utilization"] == 75.0
        assert smi_info["temperature"] == 65.0
        assert smi_info["power_usage"] == 350.0

    @patch('subprocess.run')
    def test_get_nvidia_smi_info_failure(self, mock_subprocess_run):
        """Test nvidia-smi failure handling."""
        # Mock failed nvidia-smi call
        mock_subprocess_run.side_effect = FileNotFoundError()
        
        manager = HardwareManager()
        smi_info = manager._get_nvidia_smi_info(0)
        
        assert smi_info == {}

    def test_select_best_gpu(self, mock_torch_cuda):
        """Test selecting best GPU."""
        manager = HardwareManager()
        
        # Should select GPU with most free memory
        best_gpu_id = manager.select_best_gpu(min_memory_mb=4000)
        assert best_gpu_id is not None
        assert isinstance(best_gpu_id, int)

    def test_select_best_gpu_insufficient_memory(self, mock_torch_cuda):
        """Test selecting best GPU with insufficient memory."""
        manager = HardwareManager()
        
        # Request more memory than available
        best_gpu_id = manager.select_best_gpu(min_memory_mb=50000)
        assert best_gpu_id is None

    def test_select_best_gpu_no_cuda(self, mock_no_cuda):
        """Test selecting best GPU without CUDA."""
        manager = HardwareManager()
        
        best_gpu_id = manager.select_best_gpu()
        assert best_gpu_id is None

    def test_optimize_memory_settings(self, mock_torch_cuda):
        """Test memory optimization recommendations."""
        manager = HardwareManager()
        
        # Create a config that needs optimization
        from flux2_lora.utils.config_manager import Config
        config = Config()
        config.training.batch_size = 16  # Large batch
        config.training.mixed_precision = "no"  # No mixed precision
        config.data.num_workers = 64  # Too many workers
        
        optimizations = manager.optimize_memory_settings(config)
        
        # Should recommend optimizations
        assert "batch_size" in optimizations or "gradient_checkpointing" in optimizations

    @patch('torch.cuda.empty_cache')
    @patch('gc.collect')
    def test_clear_gpu_cache(self, mock_gc, mock_empty_cache, mock_torch_cuda):
        """Test clearing GPU cache."""
        manager = HardwareManager()
        manager.clear_gpu_cache()
        
        mock_empty_cache.assert_called_once()
        mock_gc.assert_called_once()

    def test_clear_gpu_cache_no_cuda(self, mock_no_cuda):
        """Test clearing GPU cache without CUDA."""
        manager = HardwareManager()
        # Should not raise an error
        manager.clear_gpu_cache()

    @patch('torch.cuda.is_available')
    @patch('torch.cuda.device')
    @patch('torch.cuda.memory_allocated')
    @patch('torch.cuda.memory_reserved')
    @patch('torch.cuda.max_memory_allocated')
    @patch('torch.cuda.get_device_properties')
    def test_monitor_memory_usage(
        self,
        mock_props,
        mock_max_allocated,
        mock_reserved,
        mock_allocated,
        mock_device,
        mock_cuda_available
    ):
        """Test memory usage monitoring."""
        # Setup mocks
        mock_cuda_available.return_value = True
        mock_allocated.return_value = 2 * 1024**3  # 2GB
        mock_reserved.return_value = 4 * 1024**3   # 4GB
        mock_max_allocated.return_value = 6 * 1024**3  # 6GB
        mock_props.return_value = Mock(total_memory=24 * 1024**3)  # 24GB
        
        manager = HardwareManager()
        memory_info = manager.monitor_memory_usage(0)
        
        assert memory_info["allocated_gb"] == 2.0
        assert memory_info["reserved_gb"] == 4.0
        assert memory_info["max_allocated_gb"] == 6.0
        assert memory_info["total_gb"] == 24.0
        assert memory_info["free_gb"] == 20.0
        assert memory_info["utilization_percent"] == (2.0 / 24.0) * 100

    def test_monitor_memory_usage_no_cuda(self, mock_no_cuda):
        """Test memory monitoring without CUDA."""
        manager = HardwareManager()
        memory_info = manager.monitor_memory_usage()
        
        assert memory_info == {}

    def test_check_h100_optimization(self, mock_torch_cuda):
        """Test H100 optimization checking."""
        manager = HardwareManager()
        recommendations = manager.check_h100_optimization()
        
        # Should return a list (possibly empty)
        assert isinstance(recommendations, list)

    def test_estimate_training_time(self):
        """Test training time estimation."""
        manager = HardwareManager()
        
        estimates = manager.estimate_training_time(
            dataset_size=1000,
            batch_size=10,
            steps_per_second=0.5
        )
        
        assert "total_steps" in estimates
        assert "estimated_time_hours" in estimates
        assert estimates["total_steps"] == "100"

    def test_print_system_info(self, mock_no_cuda):
        """Test printing system info (coverage test)."""
        manager = HardwareManager()
        # Should not raise an error
        manager.print_system_info()

    def test_print_gpu_info(self, mock_no_cuda):
        """Test printing GPU info (coverage test)."""
        manager = HardwareManager()
        # Should not raise an error
        manager.print_gpu_info()


class TestGlobalHardwareManager:
    """Test global hardware manager instance."""

    def test_global_instance(self):
        """Test that global instance is available."""
        from flux2_lora.utils.hardware_utils import hardware_manager
        assert isinstance(hardware_manager, HardwareManager)