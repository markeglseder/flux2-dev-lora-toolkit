"""
Unit tests for training logger module.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import numpy as np

from flux2_lora.monitoring.logger import TrainingLogger


class TestTrainingLogger:
    """Test cases for TrainingLogger."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)

    def test_initialization_tensorboard_only(self, temp_dir):
        """Test logger initialization with TensorBoard only."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        assert logger.log_dir == temp_dir / "logs"
        assert logger.use_wandb is False
        assert logger.wandb_run is None
        assert hasattr(logger, "tb_writer")

        logger.close()

    def test_initialization_with_wandb_disabled(self, temp_dir):
        """Test logger initialization with WandB disabled."""
        logger = TrainingLogger(
            log_dir=temp_dir / "logs", use_wandb=False, wandb_project="test-project"
        )

        assert logger.use_wandb is False
        assert logger.wandb_run is None

        logger.close()

    @patch("flux2_lora.monitoring.logger.wandb")
    def test_initialization_with_wandb_enabled(self, mock_wandb, temp_dir):
        """Test logger initialization with WandB enabled."""
        mock_wandb.init.return_value = Mock()

        logger = TrainingLogger(
            log_dir=temp_dir / "logs",
            use_wandb=True,
            wandb_project="test-project",
            experiment_name="test-run",
        )

        assert logger.use_wandb is True
        assert logger.wandb_run is not None
        mock_wandb.init.assert_called_once()

        logger.close()

    def test_log_scalar(self, temp_dir):
        """Test logging scalar values."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        logger.log_scalar("test_metric", 42.0, step=10)
        logger.log_scalar("grouped/metric", 3.14, step=20, group="custom")

        logger.close()

        # Check that TensorBoard files were created
        log_files = list((temp_dir / "logs").glob("events.out.tfevents.*"))
        assert len(log_files) > 0

    def test_log_scalars(self, temp_dir):
        """Test logging multiple scalars."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        values = {"loss": 0.5, "accuracy": 0.95}
        logger.log_scalars("training", values, step=100)

        logger.close()

    def test_log_training_metrics(self, temp_dir):
        """Test logging comprehensive training metrics."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        logger.log_training_metrics(
            loss=0.123,
            learning_rate=1e-4,
            grad_norm=0.05,
            step_time=0.8,
            memory_usage_mb=1024.0,
            step=50,
        )

        logger.close()

    def test_log_validation_metrics(self, temp_dir):
        """Test logging validation metrics."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        logger.log_validation_metrics(
            validation_loss=0.089, clip_score=0.87, aesthetic_score=0.92, step=200
        )

        logger.close()

    def test_log_text(self, temp_dir):
        """Test logging text information."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        logger.log_text("config", "learning_rate: 1e-4", step=1)

        logger.close()

    @patch("PIL.Image.fromarray")
    def test_log_image_tensor(self, mock_pil, temp_dir):
        """Test logging image from tensor."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        # Create dummy tensor
        image_tensor = torch.randn(3, 64, 64)

        logger.log_image("test_image", image_tensor, step=10, dataformats="CHW")

        logger.close()

    def test_log_images_multiple(self, temp_dir):
        """Test logging multiple images."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        # Create dummy tensors
        images = [torch.randn(3, 32, 32) for _ in range(3)]

        logger.log_images("batch_images", images, step=25, nrow=2)

        logger.close()

    @patch("psutil.cpu_percent", side_effect=ImportError("No module named 'psutil'"))
    @patch("psutil.virtual_memory", side_effect=ImportError("No module named 'psutil'"))
    def test_get_system_metrics_without_psutil(
        self, mock_virtual_memory, mock_cpu_percent, temp_dir
    ):
        """Test system metrics when psutil is not available."""
        metrics = TrainingLogger.get_system_metrics()

        # Should still work and return GPU metrics if available
        assert isinstance(metrics, dict)

    def test_log_system_metrics(self, temp_dir):
        """Test logging system metrics."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        logger.log_system_metrics(step=100)

        logger.close()

    def test_context_manager(self, temp_dir):
        """Test using logger as context manager."""
        with TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False) as logger:
            logger.log_scalar("test", 1.0, step=1)

        # Logger should be closed automatically

    def test_hyperparameters_logging(self, temp_dir):
        """Test logging hyperparameters."""
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=False)

        config = {"learning_rate": 1e-4, "batch_size": 4}
        metrics = {"initial_loss": 1.5}

        logger.log_hyperparameters(config, metrics)

        logger.close()

    @patch("flux2_lora.monitoring.logger.wandb")
    def test_wandb_error_handling(self, mock_wandb, temp_dir):
        """Test WandB error handling during initialization."""
        mock_wandb.init.side_effect = Exception("Init failed")

        # Should not raise exception, just disable WandB
        logger = TrainingLogger(log_dir=temp_dir / "logs", use_wandb=True, wandb_project="test")

        assert logger.use_wandb is False
        assert logger.wandb_run is None

        logger.close()
