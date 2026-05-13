"""
Unit tests for LoRA configuration.

Tests LoRA configuration classes, presets, and utilities.
"""

import pytest
from peft import LoraConfig, TaskType

from flux2_lora.core.lora_config import (
    FluxLoRAConfig,
    LoRAConfigPresets,
    estimate_lora_memory_usage,
    validate_lora_config,
)


class TestFluxLoRAConfig:
    """Test FluxLoRAConfig class."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = FluxLoRAConfig()
        
        assert config.rank == 16
        assert config.alpha == 16.0
        assert config.dropout == 0.0
        assert config.use_dora is False
        assert config.bias == "none"
        assert config.init_lora_weights is True
        assert len(config.target_modules) > 0
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Valid config
        config = FluxLoRAConfig(rank=32, alpha=32.0, dropout=0.1)
        assert config.rank == 32
        assert config.alpha == 32.0
        assert config.dropout == 0.1
        
        # Invalid rank
        with pytest.raises(ValueError, match="rank must be between 1 and 256"):
            FluxLoRAConfig(rank=0)
        
        with pytest.raises(ValueError, match="rank must be between 1 and 256"):
            FluxLoRAConfig(rank=300)
        
        # Invalid alpha
        with pytest.raises(ValueError, match="alpha must be between 0.1 and 128.0"):
            FluxLoRAConfig(alpha=0.05)
        
        with pytest.raises(ValueError, match="alpha must be between 0.1 and 128.0"):
            FluxLoRAConfig(alpha=200.0)
        
        # Invalid dropout
        with pytest.raises(ValueError, match="dropout must be between 0.0 and 1.0"):
            FluxLoRAConfig(dropout=-0.1)
        
        with pytest.raises(ValueError, match="dropout must be between 0.0 and 1.0"):
            FluxLoRAConfig(dropout=1.5)
        
        # Invalid bias
        with pytest.raises(ValueError, match="bias must be one of"):
            FluxLoRAConfig(bias="invalid")
        
        # Empty target modules
        with pytest.raises(ValueError, match="target_modules cannot be empty"):
            FluxLoRAConfig(target_modules=[])
    
    def test_to_peft_config(self):
        """Test conversion to PEFT LoraConfig."""
        config = FluxLoRAConfig(rank=8, alpha=16.0, dropout=0.1)
        peft_config = config.to_peft_config()
        
        assert isinstance(peft_config, LoraConfig)
        assert peft_config.r == 8
        assert peft_config.lora_alpha == 16.0
        assert peft_config.lora_dropout == 0.1
        assert peft_config.task_type == TaskType.FEATURE_EXTRACTION
    
    def test_parameter_estimation(self):
        """Test parameter count estimation."""
        config = FluxLoRAConfig(rank=16, target_modules=["to_k", "to_q", "to_v", "to_out.0"])
        
        param_count = config.get_trainable_parameters_count(1000000)
        assert param_count > 0
        assert isinstance(param_count, int)
    
    def test_memory_overhead_estimation(self):
        """Test memory overhead estimation."""
        config = FluxLoRAConfig(rank=16)
        
        overhead_mb = config.get_memory_overhead_mb()
        assert overhead_mb > 0
        assert isinstance(overhead_mb, float)
    
    def test_dict_conversion(self):
        """Test dictionary conversion."""
        original_config = FluxLoRAConfig(rank=32, alpha=64.0, dropout=0.2)
        
        # Test to_dict
        config_dict = original_config.to_dict()
        assert isinstance(config_dict, dict)
        assert config_dict["rank"] == 32
        assert config_dict["alpha"] == 64.0
        assert config_dict["dropout"] == 0.2
        
        # Test from_dict
        new_config = FluxLoRAConfig.from_dict(config_dict)
        assert new_config.rank == original_config.rank
        assert new_config.alpha == original_config.alpha
        assert new_config.dropout == original_config.dropout
    
    def test_copy_with_overrides(self):
        """Test copying with parameter overrides."""
        original = FluxLoRAConfig(rank=16, alpha=16.0)
        
        # Copy with overrides
        copy = original.copy(rank=32, dropout=0.1)
        
        assert copy.rank == 32  # Overridden
        assert copy.alpha == 16.0  # Preserved
        assert copy.dropout == 0.1  # Overridden


class TestLoRAConfigPresets:
    """Test LoRA configuration presets."""
    
    def test_character_preset(self):
        """Test character LoRA preset."""
        config = LoRAConfigPresets.character_lora()
        
        assert config.rank == 32
        assert config.alpha == 32.0
        assert config.dropout == 0.1
        assert config.use_dora is False
        assert "to_k" in config.target_modules
    
    def test_style_preset(self):
        """Test style LoRA preset."""
        config = LoRAConfigPresets.style_lora()
        
        assert config.rank == 16
        assert config.alpha == 16.0
        assert config.dropout == 0.05
        assert config.use_dora is True
        assert len(config.target_modules) > 4  # Includes additional modules
    
    def test_concept_preset(self):
        """Test concept LoRA preset."""
        config = LoRAConfigPresets.concept_lora()
        
        assert config.rank == 24
        assert config.alpha == 24.0
        assert config.dropout == 0.0
        assert config.use_dora is False
    
    def test_lightweight_preset(self):
        """Test lightweight LoRA preset."""
        config = LoRAConfigPresets.lightweight_lora()
        
        assert config.rank == 8
        assert config.alpha == 8.0
        assert config.dropout == 0.0
        assert len(config.target_modules) == 3  # Minimal modules
    
    def test_high_quality_preset(self):
        """Test high quality LoRA preset."""
        config = LoRAConfigPresets.high_quality_lora()
        
        assert config.rank == 64
        assert config.alpha == 64.0
        assert config.dropout == 0.1
        assert config.use_dora is True
        assert len(config.target_modules) >= 6  # All modules
    
    def test_get_preset(self):
        """Test getting preset by name."""
        # Test valid presets
        character = LoRAConfigPresets.get_preset("character")
        assert isinstance(character, FluxLoRAConfig)
        assert character.rank == 32
        
        style = LoRAConfigPresets.get_preset("style")
        assert isinstance(style, FluxLoRAConfig)
        assert style.use_dora is True
        
        # Test invalid preset
        with pytest.raises(ValueError, match="Unknown preset"):
            LoRAConfigPresets.get_preset("invalid_preset")
    
    def test_list_presets(self):
        """Test listing available presets."""
        presets = LoRAConfigPresets.list_presets()
        
        assert isinstance(presets, list)
        assert "character" in presets
        assert "style" in presets
        assert "concept" in presets
        assert "lightweight" in presets
        assert "high_quality" in presets


class TestLoRAUtilities:
    """Test LoRA utility functions."""
    
    def test_validate_lora_config(self):
        """Test LoRA configuration validation."""
        # Good config
        good_config = FluxLoRAConfig(rank=16, alpha=16.0)
        warnings = validate_lora_config(good_config)
        assert isinstance(warnings, list)
        
        # Config with potential issues
        risky_config = FluxLoRAConfig(rank=64, alpha=128.0, dropout=0.3)
        warnings = validate_lora_config(risky_config)
        assert len(warnings) > 0
        assert any("overfitting" in w.lower() for w in warnings)
    
    def test_estimate_lora_memory_usage(self):
        """Test LoRA memory usage estimation."""
        config = FluxLoRAConfig(rank=16)
        
        memory_est = estimate_lora_memory_usage(config, batch_size=4)
        
        assert isinstance(memory_est, dict)
        assert "base_model_mb" in memory_est
        assert "lora_parameters_mb" in memory_est
        assert "gradients_mb" in memory_est
        assert "optimizer_mb" in memory_est
        assert "activations_mb" in memory_est
        assert "total_mb" in memory_est
        
        # Check that all values are positive
        for key, value in memory_est.items():
            assert value >= 0, f"{key} should be non-negative"
        
        # Check that total is sum of components
        expected_total = (
            memory_est["base_model_mb"] +
            memory_est["lora_parameters_mb"] +
            memory_est["gradients_mb"] +
            memory_est["optimizer_mb"] +
            memory_est["activations_mb"]
        )
        assert abs(memory_est["total_mb"] - expected_total) < 1.0  # Allow small rounding error
    
    def test_memory_usage_scales_with_batch_size(self):
        """Test that memory usage scales with batch size."""
        config = FluxLoRAConfig(rank=16)
        
        memory_small = estimate_lora_memory_usage(config, batch_size=2)
        memory_large = estimate_lora_memory_usage(config, batch_size=8)
        
        # Activation memory should scale with batch size
        assert memory_large["activations_mb"] > memory_small["activations_mb"]
        
        # Other components should be the same
        assert memory_large["lora_parameters_mb"] == memory_small["lora_parameters_mb"]
        assert memory_large["gradients_mb"] == memory_small["gradients_mb"]