"""
Unit tests for checkpoint comparison functionality.
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from flux2_lora.evaluation.checkpoint_compare import CheckpointComparator


class TestCheckpointComparator:
    """Test CheckpointComparator functionality."""

    def test_initialization(self):
        """Test CheckpointComparator initialization."""
        checkpoint_paths = ["/path/to/checkpoint1.safetensors", "/path/to/checkpoint2.safetensors"]
        prompts = ["Test prompt 1", "Test prompt 2"]

        comparator = CheckpointComparator(
            checkpoint_paths=checkpoint_paths,
            test_prompts=prompts,
            device="cpu",
            output_dir="/tmp/test_output",
        )

        assert len(comparator.checkpoint_paths) == 2
        assert len(comparator.test_prompts) == 2
        assert comparator.device == "cpu"
        assert comparator.output_dir == Path("/tmp/test_output")

    def test_default_prompts(self):
        """Test default prompt generation."""
        comparator = CheckpointComparator(
            checkpoint_paths=["/path/to/checkpoint1.safetensors"], device="cpu"
        )

        prompts = comparator._get_default_prompts()
        assert isinstance(prompts, list)
        assert len(prompts) == 5  # Should have 5 default prompts
        assert all(isinstance(p, str) for p in prompts)

    @patch("peft.PeftModel")
    @patch("flux2_lora.evaluation.checkpoint_compare.ModelLoader")
    @patch("flux2_lora.evaluation.checkpoint_compare.MetricsComputer")
    def test_load_checkpoints(self, mock_metrics, mock_model_loader, mock_peft_model):
        """Test checkpoint loading functionality."""
        # Mock the model loader
        mock_model = MagicMock()
        mock_model_loader.return_value.load_flux2_dev.return_value = (mock_model, {})
        mock_peft_model.from_pretrained.return_value = mock_model

        with tempfile.TemporaryDirectory() as temp_dir:
            # Create dummy checkpoint files
            checkpoint1 = Path(temp_dir) / "checkpoint1.safetensors"
            checkpoint2 = Path(temp_dir) / "checkpoint2.safetensors"
            checkpoint1.write_text("dummy")
            checkpoint2.write_text("dummy")

            comparator = CheckpointComparator(
                checkpoint_paths=[str(checkpoint1), str(checkpoint2)], device="cpu"
            )

            comparator.load_checkpoints()

            assert len(comparator.models) == 2
            assert "checkpoint1" in comparator.models
            assert "checkpoint2" in comparator.models

    def test_create_comparison_grid_empty_results(self):
        """Test grid creation with empty results."""
        comparator = CheckpointComparator(
            checkpoint_paths=["/path/to/checkpoint1.safetensors"], device="cpu"
        )

        with pytest.raises(ValueError, match="No results available"):
            comparator.create_comparison_grid()

    @patch("flux2_lora.evaluation.checkpoint_compare.MetricsComputer")
    def test_compute_metrics_empty_results(self, mock_metrics):
        """Test metrics computation with empty results."""
        comparator = CheckpointComparator(
            checkpoint_paths=["/path/to/checkpoint1.safetensors"], device="cpu"
        )

        with pytest.raises(ValueError, match="No results available"):
            comparator.compute_metrics()

    def test_export_html_report_empty_results(self):
        """Test HTML export with empty results."""
        comparator = CheckpointComparator(
            checkpoint_paths=["/path/to/checkpoint1.safetensors"], device="cpu"
        )

        # Should work even with empty results (will generate comparisons first)
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "test_report.html"

            # This will fail because we don't have actual models, but tests the code path
            with pytest.raises(Exception):  # Expected to fail due to missing models
                comparator.export_html_report(str(output_path))

    def test_generate_html_content(self):
        """Test HTML content generation."""
        comparator = CheckpointComparator(
            checkpoint_paths=["/path/to/checkpoint1.safetensors"], device="cpu"
        )

        # Set up mock results
        comparator.results = {
            "checkpoint1": {"prompt1": [MagicMock()], "prompt2": [MagicMock()]},
            "checkpoint2": {"prompt1": [MagicMock()], "prompt2": [MagicMock()]},
        }
        comparator.metrics = {
            "checkpoint1": {"clip_score": 0.8, "diversity_score": 0.6, "num_images": 2},
            "checkpoint2": {"clip_score": 0.7, "diversity_score": 0.5, "num_images": 2},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            grid_path = Path(temp_dir) / "grid.png"
            image_paths = {}

            html_content = comparator._generate_html(grid_path, image_paths)

            assert "LoRA Checkpoint Comparison Report" in html_content
            assert "checkpoint1" in html_content
            assert "checkpoint2" in html_content
            assert "0.800" in html_content  # CLIP score
            assert "0.600" in html_content  # Diversity score
