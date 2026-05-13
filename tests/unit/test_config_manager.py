"""
Unit tests for configuration manager.
"""

import json
import pytest
import yaml
from pathlib import Path

from flux2_lora.utils.config_manager import (
    Config,
    ConfigManager,
    ModelConfig,
    LoRAConfig,
    TrainingConfig,
    DataConfig,
    ValidationConfig,
    OutputConfig,
    LoggingConfig,
    SecurityConfig,
)


class TestConfigClasses:
    """Test individual configuration classes."""

    def test_model_config_valid(self):
        """Test valid ModelConfig creation."""
        config = ModelConfig(
            base_model="test/model",
            dtype="bfloat16",
            device="cuda"
        )
        assert config.base_model == "test/model"
        assert config.dtype == "bfloat16"
        assert config.device == "cuda"

    def test_model_config_invalid_dtype(self):
        """Test ModelConfig with invalid dtype."""
        with pytest.raises(ValueError, match="dtype must be one of"):
            ModelConfig(dtype="invalid")

    def test_model_config_invalid_attention(self):
        """Test ModelConfig with invalid attention implementation."""
        with pytest.raises(ValueError, match="attention_implementation must be one of"):
            ModelConfig(attention_implementation="invalid")

    def test_lora_config_valid(self):
        """Test valid LoRAConfig creation."""
        config = LoRAConfig(rank=16, alpha=16.0, dropout=0.0)
        assert config.rank == 16
        assert config.alpha == 16.0
        assert config.dropout == 0.0

    def test_lora_config_invalid_rank(self):
        """Test LoRAConfig with invalid rank."""
        with pytest.raises(ValueError, match="rank must be between 1 and 256"):
            LoRAConfig(rank=300)

    def test_lora_config_invalid_alpha(self):
        """Test LoRAConfig with invalid alpha."""
        with pytest.raises(ValueError, match="alpha must be between 0.1 and 128.0"):
            LoRAConfig(alpha=200.0)

    def test_training_config_valid(self):
        """Test valid TrainingConfig creation."""
        config = TrainingConfig(
            learning_rate=1e-4,
            batch_size=4,
            max_steps=1000
        )
        assert config.learning_rate == 1e-4
        assert config.batch_size == 4
        assert config.max_steps == 1000

    def test_training_config_invalid_lr(self):
        """Test TrainingConfig with invalid learning rate."""
        with pytest.raises(ValueError, match="learning_rate must be between"):
            TrainingConfig(learning_rate=1.0)

    def test_data_config_valid(self):
        """Test valid DataConfig creation."""
        config = DataConfig(
            dataset_path="./test",
            resolution=1024,
            caption_format="auto"
        )
        assert config.dataset_path == "./test"
        assert config.resolution == 1024
        assert config.caption_format == "auto"

    def test_data_config_invalid_resolution(self):
        """Test DataConfig with invalid resolution."""
        with pytest.raises(ValueError, match="resolution must be one of"):
            DataConfig(resolution=999)


class TestConfig:
    """Test main Config class."""

    def test_config_from_dict(self, sample_config_dict):
        """Test creating Config from dictionary."""
        config = Config.from_dict(sample_config_dict)
        
        assert config.model.base_model == "test/model"
        assert config.lora.rank == 8
        assert config.training.learning_rate == 1e-4
        assert config.data.resolution == 512
        assert config.validation.enable is True
        assert config.output.output_dir == "./test_output"
        assert config.logging.log_level == "INFO"
        assert config.security.max_file_size_mb == 10

    def test_config_to_dict(self, sample_config):
        """Test converting Config to dictionary."""
        config_dict = sample_config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert "model" in config_dict
        assert "lora" in config_dict
        assert "training" in config_dict
        assert config_dict["model"]["base_model"] == "test/model"
        assert config_dict["lora"]["rank"] == 8

    def test_config_roundtrip(self, sample_config_dict):
        """Test Config -> dict -> Config roundtrip."""
        config1 = Config.from_dict(sample_config_dict)
        config_dict = config1.to_dict()
        config2 = Config.from_dict(config_dict)
        
        assert config1.model.base_model == config2.model.base_model
        assert config1.lora.rank == config2.lora.rank
        assert config1.training.learning_rate == config2.training.learning_rate


class TestConfigManager:
    """Test ConfigManager class."""

    def test_load_config_from_yaml(self, config_manager, temp_dir, sample_config_dict):
        """Test loading config from YAML file."""
        # Create test YAML file
        config_file = temp_dir / "test_config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(sample_config_dict, f)
        
        # Load config
        config = config_manager.load_config(str(config_file))
        
        assert config.model.base_model == "test/model"
        assert config.lora.rank == 8
        assert config.training.learning_rate == 1e-4

    def test_load_config_nonexistent_file(self, config_manager):
        """Test loading config from non-existent file."""
        with pytest.raises(FileNotFoundError):
            config_manager.load_config("nonexistent.yaml")

    def test_load_config_invalid_yaml(self, config_manager, temp_dir):
        """Test loading config from invalid YAML file."""
        # Create invalid YAML file
        config_file = temp_dir / "invalid.yaml"
        config_file.write_text("invalid: yaml: content: [")
        
        with pytest.raises(ValueError, match="Invalid YAML"):
            config_manager.load_config(str(config_file))

    def test_save_config(self, config_manager, temp_dir, sample_config):
        """Test saving config to YAML file."""
        output_file = temp_dir / "output_config.yaml"
        
        config_manager.save_config(sample_config, str(output_file))
        
        assert output_file.exists()
        
        # Load and verify
        with open(output_file, "r") as f:
            saved_dict = yaml.safe_load(f)
        
        assert saved_dict["model"]["base_model"] == "test/model"
        assert saved_dict["lora"]["rank"] == 8

    def test_merge_configs(self, config_manager, sample_config):
        """Test merging configurations."""
        override_dict = {
            "training": {
                "learning_rate": 5e-4,
                "batch_size": 8,
            },
            "lora": {
                "rank": 32,
            }
        }
        
        merged = config_manager.merge_configs(sample_config, override_dict)
        
        # Check merged values
        assert merged.training.learning_rate == 5e-4
        assert merged.training.batch_size == 8
        assert merged.lora.rank == 32
        
        # Check original values are preserved
        assert merged.training.max_steps == 10  # from original
        assert merged.lora.alpha == 8.0  # from original

    def test_deep_merge(self, config_manager):
        """Test deep merge functionality."""
        base = {
            "level1": {
                "level2": {
                    "value1": "original",
                    "value2": "original"
                },
                "value3": "original"
            }
        }
        
        override = {
            "level1": {
                "level2": {
                    "value1": "overridden"
                },
                "value4": "new"
            }
        }
        
        result = config_manager._deep_merge(base, override)
        
        assert result["level1"]["level2"]["value1"] == "overridden"
        assert result["level1"]["level2"]["value2"] == "original"
        assert result["level1"]["value3"] == "original"
        assert result["level1"]["value4"] == "new"

    def test_validate_config_values_warnings(self, config_manager, sample_config):
        """Test configuration validation warnings."""
        # Create config with potential issues
        config = Config()
        config.training.learning_rate = 1e-2  # Too high
        config.training.batch_size = 16  # Large batch
        config.lora.rank = 128  # High rank
        config.data.resolution = 1536  # High resolution
        config.validation.every_n_steps = 1000  # Too infrequent
        
        warnings = config_manager.validate_config_values(config)
        
        assert len(warnings) > 0
        assert any("High learning rate" in w for w in warnings)
        assert any("Large batch size" in w for w in warnings)
        assert any("High LoRA rank" in w for w in warnings)

    def test_list_presets(self, config_manager, temp_dir):
        """Test listing available presets."""
        # Create preset files
        presets_dir = temp_dir / "presets"
        presets_dir.mkdir()
        
        (presets_dir / "preset1.yaml").touch()
        (presets_dir / "preset2.yaml").touch()
        (presets_dir / "other.txt").touch()
        
        # Mock the presets directory
        with pytest.MonkeyPatch().context() as m:
            m.setattr(
                config_manager.__class__,
                "_load_schema",
                lambda self: None  # Skip schema loading
            )
            
            # Override the preset path
            original_path = config_manager.schema_path
            config_manager.schema_path = temp_dir / "schema.json"
            
            try:
                presets = config_manager.list_presets()
                assert "preset1" in presets
                assert "preset2" in presets
                assert "other" not in presets
            finally:
                config_manager.schema_path = original_path