"""
Unit tests for optimizer module.
"""

import pytest
import torch
import torch.nn as nn

from flux2_lora.core.optimizer import (
    OptimizerFactory,
    SchedulerFactory,
    GradientScalerFactory,
    OptimizerManager,
)
from flux2_lora.utils.config_manager import TrainingConfig


class TestOptimizerFactory:
    """Test cases for OptimizerFactory."""
    
    def test_create_adamw_optimizer(self):
        """Test creating AdamW optimizer."""
        config = TrainingConfig(optimizer="adamw", learning_rate=1e-4)
        model = nn.Linear(10, 1)
        
        optimizer = OptimizerFactory.create_optimizer(model.parameters(), config)
        
        assert isinstance(optimizer, torch.optim.AdamW)
        assert optimizer.defaults['lr'] == 1e-4
        assert optimizer.defaults['weight_decay'] == 0.01
    
    def test_create_adam_optimizer(self):
        """Test creating Adam optimizer."""
        config = TrainingConfig(optimizer="adam", learning_rate=2e-4)
        model = nn.Linear(10, 1)
        
        optimizer = OptimizerFactory.create_optimizer(model.parameters(), config)
        
        assert isinstance(optimizer, torch.optim.Adam)
        assert optimizer.defaults['lr'] == 2e-4
        assert optimizer.defaults['weight_decay'] == 0.0
    
    def test_create_sgd_optimizer(self):
        """Test creating SGD optimizer."""
        config = TrainingConfig(optimizer="sgd", learning_rate=1e-3)
        model = nn.Linear(10, 1)
        
        optimizer = OptimizerFactory.create_optimizer(model.parameters(), config)
        
        assert isinstance(optimizer, torch.optim.SGD)
        assert optimizer.defaults['lr'] == 1e-3
        assert optimizer.defaults['momentum'] == 0.9
    
    def test_unsupported_optimizer(self):
        """Test error handling for unsupported optimizer."""
        # Create config without validation
        config = TrainingConfig(optimizer="adamw")  # Use valid optimizer first
        config.optimizer = "unsupported"  # Then override to test factory validation
        model = nn.Linear(10, 1)
        
        with pytest.raises(ValueError, match="Unsupported optimizer"):
            OptimizerFactory.create_optimizer(model.parameters(), config)
    
    def test_get_parameter_groups(self):
        """Test parameter group creation."""
        # Create a simple model with different parameter types
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.Linear(5, 1)
        )
        
        # Manually set some parameters to simulate LoRA
        for name, param in model.named_parameters():
            if "weight" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        
        param_groups = OptimizerFactory.get_parameter_groups(model)
        
        assert isinstance(param_groups, list)
        assert len(param_groups) >= 1
    
    def test_validate_optimizer_config(self):
        """Test optimizer configuration validation."""
        # Test valid config
        config = TrainingConfig(learning_rate=1e-4)
        warnings = OptimizerFactory.validate_optimizer_config(config)
        assert isinstance(warnings, list)
        
        # Test high learning rate
        config = TrainingConfig(learning_rate=1e-2)
        warnings = OptimizerFactory.validate_optimizer_config(config)
        assert len(warnings) > 0
        assert any("high learning rate" in w.lower() for w in warnings)


class TestSchedulerFactory:
    """Test cases for SchedulerFactory."""
    
    def test_create_constant_scheduler(self):
        """Test creating constant scheduler."""
        config = TrainingConfig(scheduler="constant")
        model = nn.Linear(10, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        
        scheduler = SchedulerFactory.create_scheduler(optimizer, config, 1000)
        
        assert isinstance(scheduler, torch.optim.lr_scheduler.ConstantLR)
    
    def test_create_cosine_scheduler(self):
        """Test creating cosine scheduler."""
        config = TrainingConfig(scheduler="cosine")
        model = nn.Linear(10, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        
        scheduler = SchedulerFactory.create_scheduler(optimizer, config, 1000)
        
        assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    
    def test_create_linear_scheduler(self):
        """Test creating linear scheduler."""
        config = TrainingConfig(scheduler="linear")
        model = nn.Linear(10, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        
        scheduler = SchedulerFactory.create_scheduler(optimizer, config, 1000)
        
        assert isinstance(scheduler, torch.optim.lr_scheduler.LinearLR)
    
    def test_unsupported_scheduler(self):
        """Test error handling for unsupported scheduler."""
        # Create config without validation
        config = TrainingConfig(scheduler="constant")  # Use valid scheduler first
        config.scheduler = "unsupported"  # Then override to test factory validation
        model = nn.Linear(10, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        
        with pytest.raises(ValueError, match="Unsupported scheduler"):
            SchedulerFactory.create_scheduler(optimizer, config, 1000)
    
    def test_validate_scheduler_config(self):
        """Test scheduler configuration validation."""
        config = TrainingConfig(scheduler="cosine", warmup_steps=100)
        warnings = SchedulerFactory.validate_scheduler_config(config, 1000)
        assert isinstance(warnings, list)
        
        # Test warmup steps too large
        config = TrainingConfig(warmup_steps=1500)
        warnings = SchedulerFactory.validate_scheduler_config(config, 1000)
        assert len(warnings) > 0
        assert any("warmup steps" in w.lower() for w in warnings)


class TestGradientScalerFactory:
    """Test cases for GradientScalerFactory."""
    
    def test_create_scaler_fp16(self):
        """Test creating scaler for FP16."""
        config = TrainingConfig(mixed_precision="fp16")
        
        scaler = GradientScalerFactory.create_scaler(config, "cuda")
        
        assert isinstance(scaler, torch.cuda.amp.GradScaler)
    
    def test_create_scaler_bf16(self):
        """Test creating scaler for BF16."""
        config = TrainingConfig(mixed_precision="bf16")
        
        scaler = GradientScalerFactory.create_scaler(config, "cuda")
        
        assert isinstance(scaler, torch.cuda.amp.GradScaler)
    
    def test_create_scaler_no_mixed_precision(self):
        """Test no scaler for full precision."""
        config = TrainingConfig(mixed_precision="no")
        
        scaler = GradientScalerFactory.create_scaler(config, "cuda")
        
        assert scaler is None
    
    def test_create_scaler_cpu_device(self):
        """Test scaler creation on CPU."""
        config = TrainingConfig(mixed_precision="fp16")
        
        scaler = GradientScalerFactory.create_scaler(config, "cpu")
        
        assert scaler is None


class TestOptimizerManager:
    """Test cases for OptimizerManager."""
    
    def test_initialization(self):
        """Test optimizer manager initialization."""
        config = TrainingConfig(
            optimizer="adamw",
            scheduler="constant",
            learning_rate=1e-4,
            mixed_precision="no"
        )
        model = nn.Linear(10, 1)
        
        manager = OptimizerManager(model, config, total_steps=1000)
        
        assert manager.optimizer is not None
        assert manager.scheduler is not None
        assert manager.scaler is None
        assert manager.total_steps == 1000
    
    def test_initialization_with_mixed_precision(self):
        """Test initialization with mixed precision."""
        config = TrainingConfig(
            optimizer="adamw",
            scheduler="constant",
            learning_rate=1e-4,
            mixed_precision="fp16"
        )
        model = nn.Linear(10, 1)
        
        manager = OptimizerManager(model, config, total_steps=1000, device="cuda")
        
        assert manager.optimizer is not None
        assert manager.scheduler is not None
        # Note: scaler might be None if CUDA not available in test environment
    
    def test_step(self):
        """Test optimizer step."""
        config = TrainingConfig(optimizer="adamw", scheduler="constant")
        model = nn.Linear(10, 1)
        
        manager = OptimizerManager(model, config, total_steps=1000)
        
        step_info = manager.step()
        
        assert isinstance(step_info, dict)
        assert 'lr' in step_info
        assert 'grad_norm' in step_info
        assert 'skipped' in step_info
    
    def test_zero_grad(self):
        """Test gradient zeroing."""
        config = TrainingConfig(optimizer="adamw")
        model = nn.Linear(10, 1)
        
        manager = OptimizerManager(model, config, total_steps=1000)
        
        # Should not raise any errors
        manager.zero_grad()
    
    def test_state_dict(self):
        """Test state dictionary operations."""
        config = TrainingConfig(optimizer="adamw", scheduler="constant")
        model = nn.Linear(10, 1)
        
        manager = OptimizerManager(model, config, total_steps=1000)
        
        state_dict = manager.get_state_dict()
        
        assert isinstance(state_dict, dict)
        assert 'optimizer' in state_dict
        assert 'scheduler' in state_dict
        assert 'current_lr' in state_dict
        assert 'config' in state_dict
        
        # Test loading state dict
        manager.load_state_dict(state_dict)
    
    def test_clip_gradients(self):
        """Test gradient clipping."""
        config = TrainingConfig(optimizer="adamw", max_grad_norm=1.0)
        model = nn.Linear(10, 1)
        
        manager = OptimizerManager(model, config, total_steps=1000)
        
        # Should not raise any errors
        manager.clip_gradients()


if __name__ == "__main__":
    pytest.main([__file__])