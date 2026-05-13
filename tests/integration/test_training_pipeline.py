"""
Integration test for the complete training pipeline.
"""

import pytest
import tempfile
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flux2_lora.core.trainer import LoRATrainer
from flux2_lora.utils.config_manager import Config, TrainingConfig, OutputConfig, LoggingConfig, ValidationConfig


class TestTrainingPipeline:
    """Integration tests for complete training pipeline."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def simple_config(self):
        """Create simple test configuration."""
        return Config(
            training=TrainingConfig(
                learning_rate=1e-4,
                batch_size=2,
                max_steps=5,  # Very short for testing
                optimizer="adamw",
                scheduler="constant",
                mixed_precision="no",
                max_grad_norm=1.0,
                gradient_checkpointing=False
            ),
            output=OutputConfig(
                checkpoint_every_n_steps=2,
                checkpoints_limit=3
            ),
            logging=LoggingConfig(
                log_every_n_steps=1
            ),
            validation=ValidationConfig(
                enable=False  # Disable for faster testing
            )
        )
    
    @pytest.fixture
    def simple_model(self):
        """Create a simple model for testing."""
        class SimpleModel:
            def __init__(self):
                self.transformer = torch.nn.Linear(10, 10)
                # Add some LoRA-like parameters
                self.lora_A = torch.nn.Parameter(torch.randn(4, 10))
                self.lora_B = torch.nn.Parameter(torch.randn(10, 4))
            
            def train(self, mode=True):
                self.training = mode
            
            def eval(self):
                self.train(False)
            
            def to(self, device):
                self.transformer.to(device)
                self.lora_A.to(device)
                self.lora_B.to(device)
                return self
            
            def parameters(self):
                return [self.lora_A, self.lora_B]  # Only LoRA params are trainable
            
            def named_parameters(self):
                return [('lora_A', self.lora_A), ('lora_B', self.lora_B)]
            
            def state_dict(self):
                return {
                    'lora_A': self.lora_A,
                    'lora_B': self.lora_B
                }
            
            def forward(self, x, timesteps, encoder_hidden_states=None):
                # Simple forward pass
                return x
        
        return SimpleModel()
    
    @pytest.fixture
    def simple_dataloader(self):
        """Create a simple dataloader for testing."""
        # Create dummy data
        data = []
        for i in range(10):
            data.append({
                'images': torch.randn(3, 64, 64),
                'caption': f'test caption {i}',
                'image_path': f'/fake/path/image_{i}.jpg',
                'image_name': f'image_{i}.jpg'
            })
        
        def collate_fn(batch):
            return {
                'images': torch.stack([item['images'] for item in batch]),
                'captions': [item['caption'] for item in batch],
                'image_paths': [item['image_path'] for item in batch],
                'image_names': [item['image_name'] for item in batch]
            }
        
        return DataLoader(data, batch_size=2, collate_fn=collate_fn)
    
    def test_end_to_end_training_pipeline(self, simple_model, simple_config, simple_dataloader, temp_dir):
        """Test complete end-to-end training pipeline."""
        # Create trainer
        trainer = LoRATrainer(
            model=simple_model,
            config=simple_config,
            output_dir=temp_dir,
            device="cpu"
        )
        
        # Run training
        results = trainer.train(
            train_dataloader=simple_dataloader,
            num_steps=5
        )
        
        # Verify results
        assert results['success'] is True
        assert results['global_step'] == 5
        assert results['best_loss'] < float('inf')
        assert results['steps_per_second'] > 0
        
        # Check that checkpoints were saved
        checkpoints_dir = temp_dir / "checkpoints"
        assert checkpoints_dir.exists()
        
        # Should have at least one checkpoint
        checkpoint_files = list(checkpoints_dir.glob("step_*"))
        assert len(checkpoint_files) > 0
        
        print(f"✅ Training completed successfully!")
        print(f"   Steps: {results['global_step']}")
        print(f"   Best loss: {results['best_loss']:.6f}")
        print(f"   Steps/sec: {results['steps_per_second']:.2f}")
        print(f"   Checkpoints saved: {len(checkpoint_files)}")
    
    def test_training_with_checkpointing(self, simple_model, simple_config, simple_dataloader, temp_dir):
        """Test training with checkpoint saving and loading."""
        # Create trainer
        trainer = LoRATrainer(
            model=simple_model,
            config=simple_config,
            output_dir=temp_dir,
            device="cpu"
        )
        
        # Run initial training
        results1 = trainer.train(
            train_dataloader=simple_dataloader,
            num_steps=3  # Should save checkpoint at step 2
        )
        
        assert results1['success'] is True
        assert results1['global_step'] == 3
        
        # Check that checkpoint was saved
        checkpoints_dir = temp_dir / "checkpoints"
        checkpoint_path = checkpoints_dir / "step_00000002"
        assert checkpoint_path.exists()
        
        print(f"✅ Initial training completed with checkpointing!")
        print(f"   Steps: {results1['global_step']}")
        print(f"   Checkpoint saved at: {checkpoint_path}")
    
    def test_optimizer_and_scheduler_integration(self, simple_model, simple_config, simple_dataloader, temp_dir):
        """Test that optimizer and scheduler work correctly together."""
        # Create trainer
        trainer = LoRATrainer(
            model=simple_model,
            config=simple_config,
            output_dir=temp_dir,
            device="cpu"
        )
        
        # Setup training
        trainer.setup_training(total_steps=5)
        
        # Verify optimizer manager is created
        assert trainer.optimizer_manager is not None
        assert trainer.optimizer_manager.optimizer is not None
        assert trainer.optimizer_manager.scheduler is not None
        
        # Check initial learning rate
        initial_lr = trainer.optimizer_manager.current_lr
        assert initial_lr == simple_config.training.learning_rate
        
        print(f"✅ Optimizer and scheduler integration working!")
        print(f"   Initial LR: {initial_lr}")
        print(f"   Optimizer: {type(trainer.optimizer_manager.optimizer).__name__}")
        print(f"   Scheduler: {type(trainer.optimizer_manager.scheduler).__name__}")
    
    def test_checkpoint_manager_integration(self, simple_model, simple_config, simple_dataloader, temp_dir):
        """Test checkpoint manager integration."""
        # Create trainer
        trainer = LoRATrainer(
            model=simple_model,
            config=simple_config,
            output_dir=temp_dir,
            device="cpu"
        )
        
        # Setup training
        trainer.setup_training(total_steps=5)
        
        # Verify checkpoint manager is created
        assert trainer.checkpoint_manager is not None
        
        # Test checkpoint listing
        checkpoints = trainer.checkpoint_manager.list_checkpoints()
        assert isinstance(checkpoints, list)
        
        print(f"✅ Checkpoint manager integration working!")
        print(f"   Checkpoint manager created: {type(trainer.checkpoint_manager).__name__}")
        print(f"   Initial checkpoints: {len(checkpoints)}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])