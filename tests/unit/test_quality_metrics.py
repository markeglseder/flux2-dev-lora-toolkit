"""
Unit tests for quality assessment functionality.
"""

import json
import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from flux2_lora.evaluation.quality_metrics import QualityAssessor, BestCheckpointSelector


class TestQualityAssessor:
    """Test QualityAssessor functionality."""

    @patch("flux2_lora.evaluation.quality_metrics.create_metrics_computer")
    @patch("flux2_lora.evaluation.quality_metrics.ModelLoader")
    def test_initialization(self, mock_model_loader, mock_metrics_computer):
        """Test QualityAssessor initialization."""
        mock_metrics_computer.return_value = MagicMock()

        assessor = QualityAssessor(device="cpu")

        assert assessor.device == "cpu"
        assert assessor.metrics_computer is not None
        assert assessor.model_loader is not None
        mock_metrics_computer.assert_called_once_with(device="cpu")

    @patch("flux2_lora.evaluation.quality_metrics.create_metrics_computer")
    @patch("flux2_lora.evaluation.quality_metrics.ModelLoader")
    @patch("flux2_lora.evaluation.quality_metrics.PeftModel")
    def test_assess_checkpoint_quality(
        self, mock_peft_model, mock_model_loader, mock_metrics_computer
    ):
        """Test checkpoint quality assessment."""
        # Mock components
        mock_metrics = MagicMock()
        mock_metrics._clip_available.return_value = True
        mock_metrics.compute_clip_score.return_value = 0.8
        mock_metrics.compute_diversity_score.return_value = 0.6
        mock_metrics.detect_overfitting.return_value = {
            "is_overfitting": False,
            "similarity_score": 0.3,
        }
        mock_metrics.compute_comprehensive_quality_score.return_value = {"quality_score": 0.75}

        mock_metrics_computer.return_value = mock_metrics

        mock_model = MagicMock()
        mock_model.return_value.images = [MagicMock()] * 3  # 3 images
        mock_model_loader.return_value.load_flux2_dev.return_value = (MagicMock(), {})
        mock_peft_model.from_pretrained.return_value = mock_model

        with tempfile.TemporaryDirectory() as temp_dir:
            # Create dummy checkpoint
            checkpoint_path = Path(temp_dir) / "test_checkpoint.safetensors"
            checkpoint_path.write_text("dummy")

            assessor = QualityAssessor()

            results = assessor.assess_checkpoint_quality(
                checkpoint_path=str(checkpoint_path),
                test_prompts=["Test prompt 1", "Test prompt 2"],
                training_images=[MagicMock()],  # Mock training image
            )

            assert results["checkpoint_name"] == "test_checkpoint"
            assert results["num_prompts"] == 2
            assert results["total_images"] == 6  # 3 images per prompt
            assert results["clip_score"] == 0.8
            assert results["diversity_score"] == 0.6
            assert results["quality_score"] == 0.75
            assert not results["is_overfitting"]

    @patch("flux2_lora.evaluation.quality_metrics.create_metrics_computer")
    @patch("flux2_lora.evaluation.quality_metrics.ModelLoader")
    def test_compare_checkpoints_quality(self, mock_model_loader, mock_metrics_computer):
        """Test comparing multiple checkpoints."""
        mock_metrics = MagicMock()
        mock_metrics._clip_available.return_value = True
        mock_metrics.compute_clip_score.return_value = 0.8
        mock_metrics.compute_diversity_score.return_value = 0.6
        mock_metrics.compute_comprehensive_quality_score.return_value = {"quality_score": 0.75}

        mock_metrics_computer.return_value = mock_metrics

        with tempfile.TemporaryDirectory() as temp_dir:
            # Create dummy checkpoints
            checkpoint1 = Path(temp_dir) / "checkpoint1.safetensors"
            checkpoint2 = Path(temp_dir) / "checkpoint2.safetensors"
            checkpoint1.write_text("dummy")
            checkpoint2.write_text("dummy")

            with patch("flux2_lora.evaluation.quality_metrics.PeftModel") as mock_peft:
                mock_model = MagicMock()
                mock_model.return_value.images = [MagicMock()] * 2
                mock_peft.from_pretrained.return_value = mock_model
                mock_model_loader.return_value.load_flux2_dev.return_value = (MagicMock(), {})

                assessor = QualityAssessor()

                results = assessor.compare_checkpoints_quality(
                    checkpoint_paths=[str(checkpoint1), str(checkpoint2)],
                    test_prompts=["Test prompt"],
                )

                assert len(results["checkpoint_results"]) == 2
                assert len(results["rankings"]) == 2
                assert results["num_checkpoints"] == 2
                assert results["best_checkpoint"] is not None

    def test_generate_overfitting_report(self):
        """Test overfitting report generation."""
        assessor = QualityAssessor()

        checkpoint_results = {
            "checkpoint_results": {
                "checkpoint1": {
                    "quality_score": 0.8,
                    "diversity_score": 0.7,
                    "is_overfitting": False,
                    "overfitting_similarity": 0.4,
                },
                "checkpoint2": {
                    "quality_score": 0.6,
                    "diversity_score": 0.5,
                    "is_overfitting": True,
                    "overfitting_similarity": 0.9,
                },
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "overfitting_report.html"

            report_path = assessor.generate_overfitting_report(
                checkpoint_results=checkpoint_results, output_path=str(output_path)
            )

            assert Path(report_path).exists()
            assert report_path == str(output_path)

            # Check HTML content
            with open(report_path, "r") as f:
                content = f.read()
                assert "LoRA Overfitting Analysis Report" in content
                assert "checkpoint1" in content
                assert "checkpoint2" in content
                assert "0.800" in content  # Quality score


class TestBestCheckpointSelector:
    """Test BestCheckpointSelector functionality."""

    def test_initialization(self):
        """Test BestCheckpointSelector initialization."""
        selector = BestCheckpointSelector(
            quality_weight=0.7,
            diversity_weight=0.3,
            overfitting_penalty=0.2,
        )

        assert selector.quality_weight == 0.7
        assert selector.diversity_weight == 0.3
        assert selector.overfitting_penalty == 0.2

    def test_initialization_invalid_weights(self):
        """Test initialization with invalid weights."""
        with pytest.raises(ValueError, match="Weights must sum to 1.0"):
            BestCheckpointSelector(quality_weight=0.5, diversity_weight=0.6)  # Sum = 1.1

    def test_select_best_checkpoint(self):
        """Test best checkpoint selection."""
        selector = BestCheckpointSelector(
            quality_weight=0.6,
            diversity_weight=0.4,
            overfitting_penalty=0.2,
        )

        comparison_results = {
            "checkpoint_results": {
                "checkpoint1": {
                    "quality_score": 0.8,
                    "diversity_score": 0.7,
                    "is_overfitting": False,
                },
                "checkpoint2": {
                    "quality_score": 0.6,
                    "diversity_score": 0.8,
                    "is_overfitting": False,
                },
                "checkpoint3": {
                    "quality_score": 0.7,
                    "diversity_score": 0.6,
                    "is_overfitting": True,  # Will get penalty
                },
            }
        }

        result = selector.select_best_checkpoint(comparison_results)

        assert "selected_checkpoint" in result
        assert "composite_score" in result
        assert "ranking" in result
        assert len(result["ranking"]) == 3
        assert "explanation" in result

        # checkpoint1 should be selected (0.6*0.8 + 0.4*0.7 = 0.48 + 0.28 = 0.76)
        # checkpoint2: (0.6*0.6 + 0.4*0.8 = 0.36 + 0.32 = 0.68)
        # checkpoint3: (0.6*0.7 + 0.4*0.6 = 0.42 + 0.24 = 0.66) * (1-0.2) = 0.528
        assert result["selected_checkpoint"] == "checkpoint1"

    def test_select_best_checkpoint_explanation(self):
        """Test selection explanation generation."""
        selector = BestCheckpointSelector(quality_weight=0.7, diversity_weight=0.3)

        comparison_results = {
            "checkpoint_results": {
                "best_checkpoint": {
                    "quality_score": 0.9,
                    "diversity_score": 0.8,
                    "is_overfitting": False,
                },
                "worse_checkpoint": {
                    "quality_score": 0.6,
                    "diversity_score": 0.5,
                    "is_overfitting": True,
                },
            }
        }

        result = selector.select_best_checkpoint(comparison_results, explain=True)

        explanation = result["explanation"]
        assert "best_checkpoint" in explanation
        assert "0.900" in explanation  # Quality score
        assert "0.800" in explanation  # Diversity score
        assert "No overfitting detected" in explanation
        assert "worse_checkpoint" in explanation

    def test_select_best_checkpoint_no_valid_checkpoints(self):
        """Test selection with no valid checkpoints."""
        selector = BestCheckpointSelector(min_quality_threshold=0.8)

        comparison_results = {
            "checkpoint_results": {
                "low_quality": {
                    "quality_score": 0.5,  # Below threshold
                    "diversity_score": 0.7,
                    "is_overfitting": False,
                }
            }
        }

        with pytest.raises(ValueError, match="No valid checkpoints found"):
            selector.select_best_checkpoint(comparison_results)

    def test_select_best_checkpoint_empty_results(self):
        """Test selection with empty results."""
        selector = BestCheckpointSelector(quality_weight=0.7, diversity_weight=0.3)

        comparison_results = {"checkpoint_results": {}}

        with pytest.raises(ValueError, match="No checkpoint results provided"):
            selector.select_best_checkpoint(comparison_results)
