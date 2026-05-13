"""
Unit tests for checkpoint manager module.
"""

import json
import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn as nn

from flux2_lora.utils.checkpoint_manager import CheckpointManager
from flux2_lora.utils.config_manager import Config


class TestCheckpointManager:
    """Test cases for CheckpointManager."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return Config()
    
    @pytest.fixture
    def model(self):
        """Create simple test model."""
        return nn.Linear(10, 1)
    
    @pytest.fixture
    def checkpoint_manager(self, temp_dir):
        """Create checkpoint manager instance."""
        return CheckpointManager(
            output_dir=temp_dir,
            checkpoints_limit=3,
            save_optimizer_state=True,
            save_scheduler_state=True,
            verify_integrity=True
        )
    
    def test_initialization(self, temp_dir):
        """Test checkpoint manager initialization."""
        manager = CheckpointManager(temp_dir)
        
        assert manager.output_dir == temp_dir
        assert manager.checkpoints_dir == temp_dir / "checkpoints"
        assert manager.checkpoints_dir.exists()
        assert manager.checkpoints_limit == 5  # default value
    
    def test_save_checkpoint_success(self, checkpoint_manager, model, config):
        """Test successful checkpoint saving."""
        # Create a simple model that can be pickled
        simple_model = torch.nn.Linear(10, 1)
        
        # Mock optimizer manager with simple data
        optimizer_manager = Mock()
        optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {'lr': 0.001}},
            'scheduler': {'state': {'step': 100}},
            'current_lr': 1e-4
        }
        
        # Mock scheduler
        optimizer_manager.scheduler = Mock()
        optimizer_manager.scheduler.state_dict.return_value = {'step': 100}
        
        result = checkpoint_manager.save_checkpoint(
            model=simple_model,
            optimizer_manager=optimizer_manager,
            step=100,
            loss=0.5,
            config=config,
            metadata={'test': 'data'},
            is_best=False
        )
        
        assert result['success'] is True
        assert result['step'] == 100
        assert result['loss'] == 0.5
        assert result['checkpoint_name'] == "step_00000100"
        
        # Check that checkpoint directory was created
        checkpoint_path = checkpoint_manager.checkpoints_dir / "step_00000100"
        assert checkpoint_path.exists()
        
        # Check metadata file
        metadata_path = checkpoint_path / "metadata.json"
        assert metadata_path.exists()
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        assert metadata['step'] == 100
        assert metadata['loss'] == 0.5
        assert metadata['metadata']['test'] == 'data'
        assert metadata['is_best'] is False
    
    def test_save_checkpoint_best(self, checkpoint_manager, model, config):
        """Test saving best checkpoint."""
        # Create a simple model that can be pickled
        simple_model = torch.nn.Linear(10, 1)
        
        # Mock optimizer manager with simple data
        optimizer_manager = Mock()
        optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {'lr': 0.001}},
            'scheduler': {'state': {'step': 100}},
            'current_lr': 1e-4
        }
        
        # Mock scheduler
        optimizer_manager.scheduler = Mock()
        optimizer_manager.scheduler.state_dict.return_value = {'step': 100}
        
        result = checkpoint_manager.save_checkpoint(
            model=simple_model,
            optimizer_manager=optimizer_manager,
            step=100,
            loss=0.3,
            config=config,
            is_best=True
        )
        
        assert result['success'] is True
        
        # Check best symlink
        best_path = checkpoint_manager.checkpoints_dir / "best"
        assert best_path.exists()
        assert best_path.is_symlink()
        assert best_path.readlink().name == "step_00000100"
    
    def test_list_checkpoints(self, checkpoint_manager, model, config):
        """Test listing checkpoints."""
        optimizer_manager = Mock()
        optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {}},
            'scheduler': {'state': {}},
            'current_lr': 1e-4
        }
        
        model.transformer = Mock()
        model.transformer.save_pretrained = Mock()
        
        # Save multiple checkpoints
        for step, loss in [(100, 0.5), (200, 0.3), (150, 0.4)]:
            checkpoint_manager.save_checkpoint(
                model=model,
                optimizer_manager=optimizer_manager,
                step=step,
                loss=loss,
                config=config
            )
        
        checkpoints = checkpoint_manager.list_checkpoints()
        
        assert len(checkpoints) == 3
        assert checkpoints[0]['step'] == 200  # Should be sorted by step (newest first)
        assert checkpoints[1]['step'] == 150
        assert checkpoints[2]['step'] == 100
    
    def test_get_best_checkpoint(self, checkpoint_manager, model, config):
        """Test getting best checkpoint."""
        optimizer_manager = Mock()
        optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {}},
            'scheduler': {'state': {}},
            'current_lr': 1e-4
        }
        
        model.transformer = Mock()
        model.transformer.save_pretrained = Mock()
        
        # Save checkpoints with different losses
        for step, loss in [(100, 0.5), (200, 0.3), (150, 0.4)]:
            checkpoint_manager.save_checkpoint(
                model=model,
                optimizer_manager=optimizer_manager,
                step=step,
                loss=loss,
                config=config
            )
        
        best_checkpoint = checkpoint_manager.get_best_checkpoint()
        
        assert best_checkpoint is not None
        assert best_checkpoint['step'] == 200  # Lowest loss
        assert best_checkpoint['loss'] == 0.3
    
    def test_get_latest_checkpoint(self, checkpoint_manager, model, config):
        """Test getting latest checkpoint."""
        optimizer_manager = Mock()
        optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {}},
            'scheduler': {'state': {}},
            'current_lr': 1e-4
        }
        
        model.transformer = Mock()
        model.transformer.save_pretrained = Mock()
        
        # Save checkpoints
        for step, loss in [(100, 0.5), (200, 0.3), (150, 0.4)]:
            checkpoint_manager.save_checkpoint(
                model=model,
                optimizer_manager=optimizer_manager,
                step=step,
                loss=loss,
                config=config
            )
        
        latest_checkpoint = checkpoint_manager.get_latest_checkpoint()
        
        assert latest_checkpoint is not None
        assert latest_checkpoint['step'] == 200  # Highest step number
    
    def test_cleanup_old_checkpoints(self, checkpoint_manager, model, config):
        """Test cleanup of old checkpoints."""
        optimizer_manager = Mock()
        optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {}},
            'scheduler': {'state': {}},
            'current_lr': 1e-4
        }
        
        model.transformer = Mock()
        model.transformer.save_pretrained = Mock()
        
        # Save more checkpoints than the limit
        for step in range(100, 700, 100):  # 6 checkpoints
            checkpoint_manager.save_checkpoint(
                model=model,
                optimizer_manager=optimizer_manager,
                step=step,
                loss=0.5,
                config=config
            )
        
        checkpoints = checkpoint_manager.list_checkpoints()
        
        # Should only keep the limit (3) most recent checkpoints
        assert len(checkpoints) <= 3
        
        # Check that the most recent checkpoints are kept
        steps = [cp['step'] for cp in checkpoints]
        assert 600 in steps  # Most recent
        assert 500 in steps
        assert 400 in steps
    
    def test_load_checkpoint_success(self, checkpoint_manager, model):
        """Test successful checkpoint loading."""
        # First save a checkpoint
        optimizer_manager = Mock()
        optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {}},
            'scheduler': {'state': {}},
            'current_lr': 1e-4
        }
        
        model.transformer = Mock()
        model.transformer.save_pretrained = Mock()
        model.transformer.load_adapter = Mock()
        
        checkpoint_manager.save_checkpoint(
            model=model,
            optimizer_manager=optimizer_manager,
            step=100,
            loss=0.5,
            config=Config()
        )
        
        # Now load it
        load_optimizer_manager = Mock()
        load_optimizer_manager.load_state_dict = Mock()
        
        result = checkpoint_manager.load_checkpoint(
            checkpoint_path=checkpoint_manager.checkpoints_dir / "step_00000100",
            model=model,
            optimizer_manager=load_optimizer_manager
        )
        
        assert result['success'] is True
        assert result['step'] == 100
        assert result['loss'] == 0.5
    
    def test_load_checkpoint_not_found(self, checkpoint_manager, model):
        """Test loading non-existent checkpoint."""
        with pytest.raises(FileNotFoundError):
            checkpoint_manager.load_checkpoint(
                checkpoint_path=checkpoint_manager.checkpoints_dir / "nonexistent",
                model=model
            )
    
    def test_export_checkpoint(self, checkpoint_manager, model, config, temp_dir):
        """Test checkpoint export."""
        optimizer_manager = Mock()
        optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {}},
            'scheduler': {'state': {}},
            'current_lr': 1e-4
        }
        
        model.transformer = Mock()
        model.transformer.save_pretrained = Mock()
        
        # Save a checkpoint
        checkpoint_manager.save_checkpoint(
            model=model,
            optimizer_manager=optimizer_manager,
            step=100,
            loss=0.5,
            config=config
        )
        
        # Export it
        export_path = temp_dir / "exported_checkpoint"
        result = checkpoint_manager.export_checkpoint(
            checkpoint_name="step_00000100",
            output_path=export_path,
            include_optimizer=False
        )
        
        assert result['success'] is True
        assert export_path.exists()
        
        # Check export manifest
        manifest_path = export_path / "export_manifest.json"
        assert manifest_path.exists()
        
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        
        assert manifest['checkpoint_name'] == "step_00000100"
        assert manifest['includes_optimizer'] is False
    
    def test_get_checkpoint_info(self, checkpoint_manager, model, config):
        """Test getting checkpoint information."""
        optimizer_manager = Mock()
        optimizer_manager.get_state_dict.return_value = {
            'optimizer': {'state': {}},
            'scheduler': {'state': {}},
            'current_lr': 1e-4
        }
        
        model.transformer = Mock()
        model.transformer.save_pretrained = Mock()
        
        # Save a checkpoint
        checkpoint_manager.save_checkpoint(
            model=model,
            optimizer_manager=optimizer_manager,
            step=100,
            loss=0.5,
            config=config,
            metadata={'test': 'data'}
        )
        
        # Get info
        info = checkpoint_manager.get_checkpoint_info("step_00000100")
        
        assert info is not None
        assert info['name'] == "step_00000100"
        assert info['step'] == 100
        assert info['loss'] == 0.5
        assert info['metadata']['test'] == 'data'
        assert info['file_count'] > 0
        assert info['total_size_mb'] > 0
    
    def test_verify_checkpoint_integrity(self, checkpoint_manager, temp_dir):
        """Test checkpoint integrity verification."""
        # Create a valid checkpoint structure
        checkpoint_path = temp_dir / "test_checkpoint"
        checkpoint_path.mkdir()
        
        # Create metadata
        metadata = {
            'step': 100,
            'loss': 0.5,
            'timestamp': 1234567890,
            'config': {'test': 'config'}
        }
        
        with open(checkpoint_path / "metadata.json", 'w') as f:
            json.dump(metadata, f)
        
        # Create a dummy LoRA weights file
        torch.save({'dummy': 'weights'}, checkpoint_path / "lora_weights.safetensors")
        
        # Should not raise any errors
        checkpoint_manager._verify_checkpoint_integrity(checkpoint_path)
        
        # Test missing metadata
        (checkpoint_path / "metadata.json").unlink()
        with pytest.raises(RuntimeError, match="Checkpoint metadata file missing"):
            checkpoint_manager._verify_checkpoint_integrity(checkpoint_path)
        
        # Test missing LoRA weights
        (checkpoint_path / "metadata.json").write_text(json.dumps(metadata))
        (checkpoint_path / "lora_weights.safetensors").unlink()
        with pytest.raises(RuntimeError, match="No LoRA weights found"):
            checkpoint_manager._verify_checkpoint_integrity(checkpoint_path)


if __name__ == "__main__":
    pytest.main([__file__])