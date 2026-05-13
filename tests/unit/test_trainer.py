"""
Unit tests for trainer module.
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch, MagicMock

from flux2_lora.core.trainer import LoRATrainer
from flux2_lora.utils.config_manager import Config


class TestLoRATrainer:
    """Test cases for LoRATrainer."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        from flux2_lora.utils.config_manager import TrainingConfig, OutputConfig, LoggingConfig, ValidationConfig
        
        return Config(
            training=TrainingConfig(
                learning_rate=1e-4,
                batch_size=2,
                max_steps=100,
                optimizer="adamw",
                scheduler="constant",
                mixed_precision="no",
                max_grad_norm=1.0,
                gradient_checkpointing=False
            ),
            output=OutputConfig(
                checkpoint_every_n_steps=50,
                checkpoints_limit=3
            ),
            logging=LoggingConfig(
                log_every_n_steps=10
            ),
            validation=ValidationConfig(
                every_n_steps=25
            )
        )
    
    @pytest.fixture
    def mock_model(self):
        """Create mock model."""
        model = Mock()
        # Mock transformer with LoRA parameters
        model.transformer = Mock()
        model.transformer.named_parameters.return_value = [
            ('lora_A.weight', torch.randn(10, 5)),
            ('lora_B.weight', torch.randn(5, 10)),
            ('base_param.weight', torch.randn(10, 10)),
        ]
        model.transformer.parameters.return_value = [
            torch.randn(10, 5),  # LoRA A
            torch.randn(5, 10),  # LoRA B
            torch.randn(10, 10),  # Base param
        ]
        model.transformer.train = Mock()
        model.transformer.eval = Mock()
        model.transformer.gradient_checkpointing_enable = Mock()
        
        # Mock model methods
        model.to = Mock(return_value=model)
        model.train = Mock()
        model.eval = Mock()
        model.named_parameters = Mock(return_value=model.transformer.named_parameters.return_value)
        model.parameters = Mock(return_value=model.transformer.parameters.return_value)
        
        return model
    
    @pytest.fixture
    def trainer(self, mock_model, config, tmp_path):
        """Create trainer instance."""
        return LoRATrainer(
            model=mock_model,
            config=config,
            output_dir=tmp_path
        )
    
    def test_initialization(self, mock_model, config, tmp_path):
        """Test trainer initialization."""
        trainer = LoRATrainer(
            model=mock_model,
            config=config,
            output_dir=tmp_path
        )
        
        assert trainer.model == mock_model
        assert trainer.config == config
        assert trainer.output_dir == tmp_path
        assert trainer.global_step == 0
        assert trainer.current_epoch == 0
        assert trainer.best_loss == float('inf')
        assert trainer.device is not None
    
    def test_setup_training(self, trainer):
        """Test training setup."""
        trainer.setup_training(total_steps=100)
        
        assert trainer.optimizer_manager is not None
        assert trainer.checkpoint_manager is not None
        assert trainer.model.train.called
    
    def test_compute_loss(self, trainer):
        """Test loss computation."""
        # Create dummy inputs
        images = torch.randn(2, 3, 64, 64)
        captions = ["test caption 1", "test caption 2"]
        
        # Mock text encoding
        with patch.object(trainer, '_encode_text') as mock_encode:
            mock_encode.return_value = torch.randn(2, 77, 4096)
            
            loss = trainer._compute_loss(images, captions)
            
            assert isinstance(loss, torch.Tensor)
            assert loss.dim() == 0  # Scalar loss
            assert loss.item() >= 0  # MSE loss should be non-negative
    
    def test_add_noise(self, trainer):
        """Test noise addition for diffusion."""
        images = torch.randn(2, 3, 64, 64)
        noise = torch.randn_like(images)
        timesteps = torch.tensor([500, 600])
        
        noisy_images = trainer._add_noise(images, noise, timesteps)
        
        assert noisy_images.shape == images.shape
        assert not torch.equal(noisy_images, images)  # Should be different
    
    def test_encode_text(self, trainer):
        """Test text encoding."""
        captions = ["test caption 1", "test caption 2"]
        
        embeddings = trainer._encode_text(captions)
        
        assert isinstance(embeddings, torch.Tensor)
        assert embeddings.shape[0] == len(captions)
        assert embeddings.device == trainer.device
    
    def test_compute_gradient_norm(self, trainer):
        """Test gradient norm computation."""
        # Mock parameters with gradients
        param1 = torch.randn(10, 5, requires_grad=True)
        param2 = torch.randn(5, 10, requires_grad=True)
        param1.grad = torch.randn_like(param1)
        param2.grad = torch.randn_like(param2)
        
        trainer.model.named_parameters.return_value = [
            ('lora_A.weight', param1),
            ('lora_B.weight', param2),
            ('base_param.weight', torch.randn(10, 10, requires_grad=False)),
        ]
        
        grad_norm = trainer._compute_gradient_norm()
        
        assert isinstance(grad_norm, float)
        assert grad_norm >= 0
    
    def test_get_memory_usage(self, trainer):
        """Test memory usage tracking."""
        with patch('torch.cuda.is_available', return_value=True):
            with patch('torch.cuda.memory_allocated', return_value=1024 * 1024 * 100):  # 100MB
                memory_usage = trainer._get_memory_usage()
                assert memory_usage == 100.0
    
    def test_update_metrics(self, trainer):
        """Test metrics updating."""
        step_result = {
            'loss': 0.5,
            'learning_rate': 1e-4,
            'grad_norm': 0.1,
            'step_time': 0.1,
            'memory_usage': 100.0
        }
        
        trainer._update_metrics(step_result)
        
        assert len(trainer.metrics['loss']) == 1
        assert trainer.metrics['loss'][0] == 0.5
        assert len(trainer.metrics['learning_rate']) == 1
        assert trainer.metrics['learning_rate'][0] == 1e-4
    
    def test_training_step_success(self, trainer):
        """Test successful training step."""
        # Mock batch
        batch = {
            'images': torch.randn(2, 3, 64, 64),
            'captions': ['test caption 1', 'test caption 2']
        }
        
        # Mock model methods
        with patch.object(trainer, '_compute_loss') as mock_loss:
            mock_loss.return_value = torch.tensor(0.5)
            
            with patch.object(trainer, '_encode_text') as mock_encode:
                mock_encode.return_value = torch.randn(2, 77, 4096)
                
                # Setup optimizer manager
                trainer.optimizer_manager = Mock()
                trainer.optimizer_manager.zero_grad = Mock()
                trainer.optimizer_manager.optimizer.step = Mock()
                trainer.optimizer_manager.scheduler.step = Mock()
                trainer.optimizer_manager.current_lr = 1e-4
                
                result = trainer._training_step(batch)
                
                assert result['success'] is True
                assert result['loss'] == 0.5
                assert result['learning_rate'] == 1e-4
                assert result['step_time'] > 0
    
    def test_training_step_failure(self, trainer):
        """Test training step failure handling."""
        # Mock batch that will cause error
        batch = {
            'images': torch.randn(2, 3, 64, 64),
            'captions': ['test caption 1', 'test caption 2']
        }
        
        # Mock loss computation to raise error
        with patch.object(trainer, '_compute_loss') as mock_loss:
            mock_loss.side_effect = Exception("Test error")
            
            result = trainer._training_step(batch)
            
            assert result['success'] is False
            assert result['error'] == "Test error"
    
    def test_save_checkpoint(self, trainer):
        """Test checkpoint saving."""
        # Setup checkpoint manager
        trainer.checkpoint_manager = Mock()
        trainer.checkpoint_manager.save_checkpoint.return_value = {
            'success': True,
            'checkpoint_path': '/tmp/checkpoint'
        }
        
        # Setup optimizer manager
        trainer.optimizer_manager = Mock()
        trainer.optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {}},
            'scheduler': {'state': {}},
            'current_lr': 1e-4
        }
        
        trainer._save_checkpoint(loss=0.5)
        
        assert trainer.checkpoint_manager.save_checkpoint.called
        call_args = trainer.checkpoint_manager.save_checkpoint.call_args
        assert call_args[1]['loss'] == 0.5
        assert call_args[1]['step'] == trainer.global_step
    
    def test_get_training_state(self, trainer):
        """Test training state retrieval."""
        # Setup some state
        trainer.global_step = 100
        trainer.current_epoch = 2
        trainer.best_loss = 0.3
        trainer.metrics['loss'] = [0.5, 0.4, 0.3]
        trainer.step_times = [0.1, 0.1, 0.1]
        
        # Setup optimizer manager
        trainer.optimizer_manager = Mock()
        trainer.optimizer_manager.current_lr = 1e-4
        
        state = trainer.get_training_state()
        
        assert state['global_step'] == 100
        assert state['current_epoch'] == 2
        assert state['best_loss'] == 0.3
        assert state['current_lr'] == 1e-4
        assert state['recent_avg_loss'] == 0.3
    
    def test_evaluate(self, trainer):
        """Test model evaluation."""
        # Mock eval dataloader
        eval_dataloader = [
            {
                'images': torch.randn(2, 3, 64, 64),
                'captions': ['test caption 1', 'test caption 2']
            }
        ]
        
        # Mock loss computation
        with patch.object(trainer, '_compute_loss') as mock_loss:
            mock_loss.return_value = torch.tensor(0.3)
            
            results = trainer.evaluate(eval_dataloader, max_steps=1)
            
            assert results['avg_loss'] == 0.3
            assert results['num_steps'] == 1
            assert len(results['eval_losses']) == 1
    
    def test_get_training_results(self, trainer):
        """Test training results generation."""
        # Setup some training history
        trainer.global_step = 100
        trainer.best_loss = 0.3
        trainer.metrics['loss'] = [0.5] * 100
        trainer.training_start_time = 0.0
        
        with patch('time.time', return_value=10.0):
            results = trainer._get_training_results()
            
            assert results['success'] is True
            assert results['global_step'] == 100
            assert results['total_time'] == 10.0
            assert results['steps_per_second'] == 10.0
            assert results['best_loss'] == 0.3
            assert results['final_loss'] == 0.5


if __name__ == "__main__":
    pytest.main([__file__])