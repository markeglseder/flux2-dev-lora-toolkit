"""
Integration tests for CLI evaluation commands.

Tests the complete evaluation pipeline including checkpoint selection.
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from flux2_lora.evaluation.quality_metrics import BestCheckpointSelector, QualityAssessor


class TestCLISelectBest:
    """Integration tests for CLI select-best command."""

    def test_select_best_integration_logic(self):
        """Test the complete select-best logic workflow."""
        # Test with pre-computed comparison results (avoiding real checkpoint loading)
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
                    "is_overfitting": True,
                },
            }
        }

        # Test the selector directly
        selector = BestCheckpointSelector(
            quality_weight=0.5,
            diversity_weight=0.5,
            overfitting_penalty=0.2,
        )

        selection_results = selector.select_best_checkpoint(comparison_results, explain=True)

        # Verify expected results
        assert selection_results["selected_checkpoint"] == "checkpoint1"
        assert abs(selection_results["composite_score"] - 0.75) < 0.01  # 0.5*0.8 + 0.5*0.7 = 0.75
        assert len(selection_results["ranking"]) == 3
        assert "explanation" in selection_results

        # Verify ranking order
        ranking = selection_results["ranking"]
        assert ranking[0]["name"] == "checkpoint1"
        assert ranking[1]["name"] == "checkpoint2"
        assert ranking[2]["name"] == "checkpoint3"

    def test_select_best_with_training_data_logic(self):
        """Test select-best logic with training data for overfitting detection."""
        # Test with comparison results that include overfitting detection
        comparison_results = {
            "checkpoint_results": {
                "good_checkpoint": {
                    "quality_score": 0.8,
                    "diversity_score": 0.7,
                    "is_overfitting": False,
                },
                "overfitting_checkpoint": {
                    "quality_score": 0.9,
                    "diversity_score": 0.8,
                    "is_overfitting": True,  # Should get penalty
                },
            }
        }

        selector = BestCheckpointSelector(
            quality_weight=0.5,
            diversity_weight=0.5,
            overfitting_penalty=0.3,
        )

        selection_results = selector.select_best_checkpoint(comparison_results, explain=True)

        # The good checkpoint should be selected despite lower raw scores
        # because overfitting_checkpoint gets penalty: (0.5*0.9 + 0.5*0.8) * (1-0.3) = 0.85 * 0.7 = 0.595
        # good_checkpoint: 0.5*0.8 + 0.5*0.7 = 0.4 + 0.35 = 0.75
        assert selection_results["selected_checkpoint"] == "good_checkpoint"
        assert abs(selection_results["composite_score"] - 0.75) < 0.01

        # Verify explanation mentions overfitting
        assert "overfitting" in selection_results["explanation"].lower()

    def test_select_best_weight_validation(self):
        """Test that BestCheckpointSelector validates weights correctly."""
        # Valid weights
        selector = BestCheckpointSelector(
            quality_weight=0.7,
            diversity_weight=0.3,
            overfitting_penalty=0.2,
        )
        assert selector.quality_weight == 0.7
        assert selector.diversity_weight == 0.3

        # Invalid weights (don't sum to 1)
        with pytest.raises(ValueError, match="Weights must sum to 1.0"):
            BestCheckpointSelector(
                quality_weight=0.5,
                diversity_weight=0.6,  # 0.5 + 0.6 = 1.1
            )

    def test_select_best_selection_algorithm(self):
        """Test the selection algorithm logic."""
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
                    "is_overfitting": True,  # Should get penalty
                },
            }
        }

        result = selector.select_best_checkpoint(comparison_results)

        assert "selected_checkpoint" in result
        assert "composite_score" in result
        assert "ranking" in result
        assert len(result["ranking"]) == 3

        # checkpoint1 should be selected (0.5*0.8 + 0.5*0.7 = 0.4 + 0.35 = 0.75)
        # checkpoint2: (0.5*0.6 + 0.5*0.8 = 0.3 + 0.4 = 0.7)
        # checkpoint3: (0.5*0.7 + 0.5*0.6 = 0.35 + 0.3 = 0.65) * (1-0.2) = 0.52
        assert result["selected_checkpoint"] == "checkpoint1"

    def test_select_best_explanation(self):
        """Test that selection explanations are generated correctly."""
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
