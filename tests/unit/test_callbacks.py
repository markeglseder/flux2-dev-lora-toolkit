"""
Unit tests for the training callbacks system.
"""

import pytest
import torch
from unittest.mock import Mock, MagicMock, patch
from pathlib import Path
import tempfile
import shutil

from flux2_lora.monitoring.callbacks import (
    TrainingCallback,
    CheckpointCallback,
    EarlyStoppingCallback,
    ValidationCallback,
    LRSchedulerCallback,
    CallbackManager,
)
from flux2_lora.monitoring.validator import ValidationSampler


class TestTrainingCallback:
    """Test the base TrainingCallback class."""

    def test_abstract_methods(self):
        """Test that TrainingCallback has abstract methods."""
        # TrainingCallback is abstract, so we can't instantiate it directly
        # But we can check that it's defined as abstract
        import abc

        assert abc.ABC in TrainingCallback.__bases__

        # Check that the abstract methods are defined
        assert hasattr(TrainingCallback, "on_train_begin")
        assert hasattr(TrainingCallback, "on_step_end")
        assert hasattr(TrainingCallback, "on_epoch_end")
        assert hasattr(TrainingCallback, "on_train_end")


class TestCheckpointCallback:
    """Test the CheckpointCallback class."""

    def setup_method(self):
        """Setup test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())

    def teardown_method(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_initialization(self):
        """Test CheckpointCallback initialization."""
        callback = CheckpointCallback(
            save_every_n_steps=100,
            output_dir=self.temp_dir / "checkpoints",
            save_best_only=True,
            monitor_metric="loss",
            save_top_k=5,
        )

        assert callback.save_every_n_steps == 100
        assert callback.save_best_only is True
        assert callback.monitor_metric == "loss"
        assert callback.save_top_k == 5

    def test_on_train_begin(self):
        """Test on_train_begin method."""
        callback = CheckpointCallback(output_dir=self.temp_dir)

        mock_trainer = Mock()
        callback.on_train_begin(mock_trainer)

    @patch("flux2_lora.monitoring.callbacks.console")
    def test_on_step_end_checkpoint_save(self, mock_console):
        """Test checkpoint saving on step end."""
        callback = CheckpointCallback(
            save_every_n_steps=50,
            output_dir=self.temp_dir,
        )

        # Mock trainer
        mock_trainer = Mock()
        mock_checkpoint_manager = Mock()
        mock_checkpoint_manager.save_checkpoint.return_value = {
            "success": True,
            "checkpoint_path": str(self.temp_dir / "checkpoint_step_50.safetensors"),
        }
        mock_trainer.checkpoint_manager = mock_checkpoint_manager
        mock_trainer.config = Mock()

        # Test step 50 (should save)
        metrics = {"loss": 0.5}
        callback.on_step_end(mock_trainer, 50, metrics)

        # Verify checkpoint was saved
        mock_checkpoint_manager.save_checkpoint.assert_called_once()

    @patch("flux2_lora.monitoring.callbacks.console")
    def test_on_step_end_no_save(self, mock_console):
        """Test that checkpoint is not saved when not at interval."""
        callback = CheckpointCallback(
            save_every_n_steps=100,
            output_dir=self.temp_dir,
        )

        mock_trainer = Mock()
        mock_checkpoint_manager = Mock()
        mock_trainer.checkpoint_manager = mock_checkpoint_manager

        # Test step 50 (should not save)
        metrics = {"loss": 0.5}
        callback.on_step_end(mock_trainer, 50, metrics)

        # Verify checkpoint was not saved
        mock_checkpoint_manager.save_checkpoint.assert_not_called()

    def test_best_checkpoint_tracking(self):
        """Test best checkpoint tracking."""
        callback = CheckpointCallback(
            output_dir=self.temp_dir,
            save_best_only=True,
            monitor_metric="loss",
        )

        # First checkpoint (best so far)
        assert callback._is_best_checkpoint({"loss": 1.0}) is True
        assert callback.best_metric_value == 1.0

        # Worse checkpoint
        assert callback._is_best_checkpoint({"loss": 1.5}) is False
        assert callback.best_metric_value == 1.0

        # Better checkpoint
        assert callback._is_best_checkpoint({"loss": 0.5}) is True
        assert callback.best_metric_value == 0.5


class TestEarlyStoppingCallback:
    """Test the EarlyStoppingCallback class."""

    def test_initialization(self):
        """Test EarlyStoppingCallback initialization."""
        callback = EarlyStoppingCallback(
            monitor="validation_loss",
            patience=5,
            min_delta=0.01,
            restore_best_weights=True,
        )

        assert callback.monitor == "validation_loss"
        assert callback.patience == 5
        assert callback.min_delta == 0.01
        assert callback.restore_best_weights is True

    def test_on_train_begin(self):
        """Test on_train_begin method."""
        callback = EarlyStoppingCallback()

        mock_trainer = Mock()
        callback.on_train_begin(mock_trainer)

    def test_early_stopping_trigger(self):
        """Test early stopping triggers correctly."""
        callback = EarlyStoppingCallback(
            monitor="loss",
            patience=2,
            min_delta=0.01,
            restore_best_weights=False,  # Disable to avoid model mocking issues
        )

        mock_trainer = Mock()
        mock_trainer.should_stop = False

        # First epoch - set baseline
        callback.on_epoch_end(mock_trainer, 1, {"loss": 1.0})
        assert not mock_trainer.should_stop
        assert callback.wait_count == 0

        # Second epoch - no improvement
        callback.on_epoch_end(mock_trainer, 2, {"loss": 1.005})  # Within min_delta
        assert not mock_trainer.should_stop
        assert callback.wait_count == 1

        # Third epoch - still no improvement
        callback.on_epoch_end(mock_trainer, 3, {"loss": 1.003})
        assert mock_trainer.should_stop  # Should stop now
        assert callback.wait_count == 2
        assert callback.stopped_epoch == 3

    def test_improvement_resets_counter(self):
        """Test that improvement resets the wait counter."""
        callback = EarlyStoppingCallback(
            monitor="loss",
            patience=2,
            min_delta=0.01,
            restore_best_weights=False,  # Disable to avoid model mocking issues
        )

        mock_trainer = Mock()
        mock_trainer.should_stop = False

        # Set baseline
        callback.on_epoch_end(mock_trainer, 1, {"loss": 1.0})
        assert callback.wait_count == 0

        # No improvement
        callback.on_epoch_end(mock_trainer, 2, {"loss": 1.005})
        assert callback.wait_count == 1

        # Improvement - should reset counter
        callback.on_epoch_end(mock_trainer, 3, {"loss": 0.9})
        assert callback.wait_count == 0
        assert not mock_trainer.should_stop

    def test_restore_best_weights(self):
        """Test best weights restoration."""
        callback = EarlyStoppingCallback(
            monitor="loss",
            patience=1,
            restore_best_weights=True,
        )

        # Mock model with named_parameters
        mock_model = Mock()
        mock_param = Mock()
        mock_param.clone.return_value = torch.tensor([1.0, 2.0])
        mock_model.named_parameters.return_value = [("layer.weight", mock_param)]

        mock_trainer = Mock()
        mock_trainer.model = mock_model
        mock_trainer.should_stop = False

        # First epoch - save weights
        callback.on_epoch_end(mock_trainer, 1, {"loss": 1.0})

        # Verify weights were saved
        assert callback.best_weights is not None
        assert "layer.weight" in callback.best_weights

        # Second epoch - trigger early stopping
        callback.on_epoch_end(mock_trainer, 2, {"loss": 1.1})  # No improvement

        # Should have tried to restore weights
        # Note: We can't easily test the actual restoration without more complex mocking


class TestValidationCallback:
    """Test the ValidationCallback class."""

    def test_initialization(self):
        """Test ValidationCallback initialization."""
        mock_validator = Mock(spec=ValidationSampler)
        callback = ValidationCallback(
            validator=mock_validator,
            every_n_steps=50,
            log_images=True,
        )

        assert callback.validator == mock_validator
        assert callback.every_n_steps == 50
        assert callback.log_images is True

    def test_on_train_begin(self):
        """Test on_train_begin method."""
        mock_validator = Mock()
        callback = ValidationCallback(mock_validator)

        mock_trainer = Mock()
        callback.on_train_begin(mock_trainer)

    @patch("flux2_lora.monitoring.callbacks.console")
    def test_on_step_end_runs_validation(self, mock_console):
        """Test validation runs on step end."""
        mock_validator = Mock()
        mock_images = [Mock()]  # Mock PIL images
        mock_validator.generate_samples.return_value = mock_images

        callback = ValidationCallback(
            validator=mock_validator,
            every_n_steps=25,
        )

        mock_trainer = Mock()
        mock_trainer.logger = Mock()

        # Test step 25 (should run validation)
        callback.on_step_end(mock_trainer, 25, {"loss": 0.5})

        # Verify validation was called
        mock_validator.generate_samples.assert_called_once_with(25)

    @patch("flux2_lora.monitoring.callbacks.console")
    def test_on_step_end_skips_validation(self, mock_console):
        """Test validation is skipped when not at interval."""
        mock_validator = Mock()
        callback = ValidationCallback(
            validator=mock_validator,
            every_n_steps=50,
        )

        mock_trainer = Mock()

        # Test step 25 (should not run validation)
        callback.on_step_end(mock_trainer, 25, {"loss": 0.5})

        # Verify validation was not called
        mock_validator.generate_samples.assert_not_called()


class TestLRSchedulerCallback:
    """Test the LRSchedulerCallback class."""

    def test_initialization(self):
        """Test LRSchedulerCallback initialization."""
        callback = LRSchedulerCallback(scheduler_step_interval="step")
        assert callback.scheduler_step_interval == "step"

    def test_on_train_begin(self):
        """Test on_train_begin method."""
        callback = LRSchedulerCallback()
        mock_trainer = Mock()
        callback.on_train_begin(mock_trainer)

    def test_on_step_end_steps_scheduler(self):
        """Test scheduler stepping on step end."""
        callback = LRSchedulerCallback(scheduler_step_interval="step")

        mock_trainer = Mock()
        mock_scheduler = Mock()
        mock_trainer.optimizer_manager.scheduler = mock_scheduler

        callback.on_step_end(mock_trainer, 1, {})

        # Should have stepped scheduler
        mock_scheduler.step.assert_called_once()

    def test_on_epoch_end_steps_scheduler(self):
        """Test scheduler stepping on epoch end."""
        callback = LRSchedulerCallback(scheduler_step_interval="epoch")

        mock_trainer = Mock()
        mock_scheduler = Mock()
        mock_trainer.optimizer_manager.scheduler = mock_scheduler

        callback.on_epoch_end(mock_trainer, 1, {})

        # Should have stepped scheduler
        mock_scheduler.step.assert_called_once()


class TestCallbackManager:
    """Test the CallbackManager class."""

    def test_initialization(self):
        """Test CallbackManager initialization."""
        callback1 = Mock(spec=TrainingCallback)
        callback2 = Mock(spec=TrainingCallback)

        manager = CallbackManager([callback1, callback2])
        assert len(manager.callbacks) == 2

    def test_add_callback(self):
        """Test adding callbacks."""
        manager = CallbackManager()
        callback = Mock(spec=TrainingCallback)

        manager.add_callback(callback)
        assert callback in manager.callbacks

    def test_remove_callback(self):
        """Test removing callbacks."""
        callback = Mock(spec=TrainingCallback)
        manager = CallbackManager([callback])

        manager.remove_callback(callback)
        assert callback not in manager.callbacks

    def test_on_train_begin_calls_all(self):
        """Test on_train_begin calls all callbacks."""
        callback1 = Mock(spec=TrainingCallback)
        callback2 = Mock(spec=TrainingCallback)
        manager = CallbackManager([callback1, callback2])

        mock_trainer = Mock()
        manager.on_train_begin(mock_trainer)

        callback1.on_train_begin.assert_called_once_with(mock_trainer)
        callback2.on_train_begin.assert_called_once_with(mock_trainer)

    def test_on_step_end_calls_all(self):
        """Test on_step_end calls all callbacks."""
        callback1 = Mock(spec=TrainingCallback)
        callback2 = Mock(spec=TrainingCallback)
        manager = CallbackManager([callback1, callback2])

        mock_trainer = Mock()
        step = 10
        metrics = {"loss": 0.5}
        manager.on_step_end(mock_trainer, step, metrics)

        callback1.on_step_end.assert_called_once_with(mock_trainer, step, metrics)
        callback2.on_step_end.assert_called_once_with(mock_trainer, step, metrics)

    def test_on_epoch_end_calls_all(self):
        """Test on_epoch_end calls all callbacks."""
        callback1 = Mock(spec=TrainingCallback)
        callback2 = Mock(spec=TrainingCallback)
        manager = CallbackManager([callback1, callback2])

        mock_trainer = Mock()
        epoch = 5
        metrics = {"validation_loss": 0.3}
        manager.on_epoch_end(mock_trainer, epoch, metrics)

        callback1.on_epoch_end.assert_called_once_with(mock_trainer, epoch, metrics)
        callback2.on_epoch_end.assert_called_once_with(mock_trainer, epoch, metrics)

    def test_on_train_end_calls_all(self):
        """Test on_train_end calls all callbacks."""
        callback1 = Mock(spec=TrainingCallback)
        callback2 = Mock(spec=TrainingCallback)
        manager = CallbackManager([callback1, callback2])

        mock_trainer = Mock()
        manager.on_train_end(mock_trainer)

        callback1.on_train_end.assert_called_once_with(mock_trainer)
        callback2.on_train_end.assert_called_once_with(mock_trainer)

    def test_error_handling(self):
        """Test error handling in callbacks."""
        callback1 = Mock(spec=TrainingCallback)
        callback1.on_train_begin.side_effect = Exception("Test error")
        callback2 = Mock(spec=TrainingCallback)

        manager = CallbackManager([callback1, callback2])

        mock_trainer = Mock()

        # Should not raise exception, but log error
        with patch("flux2_lora.monitoring.callbacks.logger") as mock_logger:
            manager.on_train_begin(mock_trainer)

            # Should have logged error for callback1
            mock_logger.error.assert_called_once()

            # Should still have called callback2
            callback2.on_train_begin.assert_called_once_with(mock_trainer)
