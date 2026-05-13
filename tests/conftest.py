"""
Test configuration and fixtures for Flux2 LoRA training toolkit.
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from flux2_lora.utils.config_manager import Config, ConfigManager


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_config_dict():
    """Sample configuration dictionary for testing."""
    return {
        "model": {
            "base_model": "test/model",
            "dtype": "bfloat16",
            "device": "cpu",
            "torch_compile": False,
        },
        "lora": {
            "rank": 8,
            "alpha": 8.0,
            "dropout": 0.0,
            "target_modules": ["to_k", "to_q", "to_v", "to_out.0"],
        },
        "training": {
            "learning_rate": 1e-4,
            "batch_size": 2,
            "max_steps": 10,
            "gradient_accumulation_steps": 2,
            "optimizer": "adamw",
            "scheduler": "constant",
            "warmup_steps": 5,
            "max_grad_norm": 1.0,
            "mixed_precision": "bf16",
            "gradient_checkpointing": False,
            "seed": 42,
        },
        "data": {
            "dataset_path": "./test_data",
            "resolution": 512,
            "caption_format": "txt",
            "center_crop": True,
            "random_flip": False,
            "num_workers": 2,
            "pin_memory": False,
            "prefetch_factor": 2,
        },
        "validation": {
            "enable": True,
            "prompts": ["A test prompt"],
            "num_inference_steps": 20,
            "guidance_scale": 7.5,
            "every_n_steps": 5,
            "num_samples": 1,
        },
        "output": {
            "output_dir": "./test_output",
            "checkpoint_every_n_steps": 5,
            "checkpoints_limit": 3,
            "save_model_config": True,
        },
        "logging": {
            "log_level": "INFO",
            "log_dir": "./test_logs",
            "tensorboard": False,
            "wandb": False,
            "log_every_n_steps": 2,
        },
        "security": {
            "max_file_size_mb": 10,
            "allowed_extensions": [".jpg", ".txt"],
            "max_training_time_hours": 1.0,
            "memory_limit_gb": 16,
        },
    }


@pytest.fixture
def sample_config(sample_config_dict):
    """Sample Config object for testing."""
    return Config.from_dict(sample_config_dict)


@pytest.fixture
def config_manager(temp_dir):
    """ConfigManager instance with temporary directory."""
    return ConfigManager()


@pytest.fixture
def mock_torch_cuda():
    """Mock torch.cuda for testing."""
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.device_count", return_value=2), \
         patch("torch.cuda.get_device_properties") as mock_props, \
         patch("torch.cuda.memory_allocated", return_value=1024**3), \
         patch("torch.cuda.memory_reserved", return_value=2*1024**3):
        
        # Mock device properties
        mock_props.return_value = Mock(
            name="NVIDIA RTX 4090",
            total_memory=24 * 1024**3,  # 24GB
        )
        yield


@pytest.fixture
def mock_no_cuda():
    """Mock no CUDA available for testing."""
    with patch("torch.cuda.is_available", return_value=False):
        yield


@pytest.fixture
def sample_dataset(temp_dir):
    """Create a sample dataset for testing."""
    dataset_dir = temp_dir / "dataset"
    dataset_dir.mkdir()
    
    # Create sample images and captions
    for i in range(5):
        # Create dummy image file (just a text file for testing)
        img_path = dataset_dir / f"image_{i:03d}.jpg"
        img_path.write_text(f"dummy image data {i}")
        
        # Create caption file
        cap_path = dataset_dir / f"image_{i:03d}.txt"
        cap_path.write_text(f"A photo of test subject {i}")
    
    return dataset_dir