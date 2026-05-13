"""
Unit tests for prompt testing functionality.
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from flux2_lora.evaluation.prompt_testing import PromptTester, PromptTest, PromptTestResult


class TestPromptTest:
    """Test PromptTest dataclass."""

    def test_prompt_test_creation(self):
        """Test PromptTest creation and validation."""
        test = PromptTest(
            name="test_basic",
            prompt="A beautiful landscape",
            expected_features=["landscape", "beautiful"],
            difficulty="easy",
            category="basic",
            trigger_position="start",
            description="Basic landscape test",
        )

        assert test.name == "test_basic"
        assert test.prompt == "A beautiful landscape"
        assert test.difficulty == "easy"
        assert test.category == "basic"
        assert test.trigger_position == "start"

    def test_prompt_test_validation(self):
        """Test PromptTest validation."""
        with pytest.raises(ValueError, match="Invalid difficulty"):
            PromptTest(
                name="test",
                prompt="test",
                expected_features=[],
                difficulty="invalid",
                category="basic",
            )

        with pytest.raises(ValueError, match="Invalid category"):
            PromptTest(
                name="test",
                prompt="test",
                expected_features=[],
                difficulty="easy",
                category="invalid",
            )


class TestPromptTester:
    """Test PromptTester functionality."""

    @patch("flux2_lora.evaluation.prompt_testing.QualityAssessor")
    @patch("flux2_lora.evaluation.prompt_testing.ModelLoader")
    def test_initialization(self, mock_model_loader, mock_quality_assessor):
        """Test PromptTester initialization."""
        mock_quality_assessor.return_value = MagicMock()

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "test_checkpoint.safetensors"
            checkpoint_path.write_text("dummy")

            tester = PromptTester(checkpoint_path=str(checkpoint_path), trigger_word="test_concept")

            assert tester.checkpoint_path == checkpoint_path
            assert tester.trigger_word == "test_concept"
            assert tester.num_inference_steps == 25
            assert tester.guidance_scale == 7.5

    def test_extract_trigger_from_checkpoint(self):
        """Test trigger word extraction from checkpoint name."""
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "my_character_lora.safetensors"

            with patch("flux2_lora.evaluation.prompt_testing.QualityAssessor"):
                with patch("flux2_lora.evaluation.prompt_testing.ModelLoader"):
                    tester = PromptTester(str(checkpoint_path))
                    trigger = tester._extract_trigger_from_checkpoint()
                    assert trigger == "my character lora"

    def test_create_test_suite(self):
        """Test comprehensive test suite creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "test.safetensors"
            checkpoint_path.write_text("dummy")

            with patch("flux2_lora.evaluation.prompt_testing.QualityAssessor"):
                with patch("flux2_lora.evaluation.prompt_testing.ModelLoader"):
                    tester = PromptTester(str(checkpoint_path), trigger_word="character")

                    test_suite = tester.create_test_suite(concept="character")

                    assert len(test_suite) > 0
                    assert all(isinstance(test, PromptTest) for test in test_suite)

                    # Check that we have different categories
                    categories = set(test.category for test in test_suite)
                    assert len(categories) > 1
                    assert "basic" in categories

                    # Check that prompts contain the concept
                    for test in test_suite:
                        assert "character" in test.prompt.lower()

    def test_create_basic_tests(self):
        """Test basic test creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "test.safetensors"
            checkpoint_path.write_text("dummy")

            with patch("flux2_lora.evaluation.prompt_testing.QualityAssessor"):
                with patch("flux2_lora.evaluation.prompt_testing.ModelLoader"):
                    tester = PromptTester(str(checkpoint_path), trigger_word="test")

                    basic_tests = tester._create_basic_tests("test")

                    assert len(basic_tests) == 3
                    assert all(test.category == "basic" for test in basic_tests)
                    assert all(test.difficulty == "easy" for test in basic_tests)

    def test_create_positioning_tests(self):
        """Test positioning test creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "test.safetensors"
            checkpoint_path.write_text("dummy")

            with patch("flux2_lora.evaluation.prompt_testing.QualityAssessor"):
                with patch("flux2_lora.evaluation.prompt_testing.ModelLoader"):
                    tester = PromptTester(str(checkpoint_path), trigger_word="test")

                    pos_tests = tester._create_positioning_tests("test")

                    assert len(pos_tests) == 4
                    assert all(test.category == "positioning" for test in pos_tests)

                    # Check trigger positions
                    positions = [test.trigger_position for test in pos_tests]
                    assert "start" in positions
                    assert "middle" in positions
                    assert "end" in positions
                    assert "multiple" in positions

    @patch("peft.PeftModel")
    @patch("flux2_lora.evaluation.prompt_testing.QualityAssessor")
    @patch("flux2_lora.evaluation.prompt_testing.ModelLoader")
    def test_run_single_test(self, mock_model_loader, mock_quality_assessor, mock_peft_model):
        """Test running a single prompt test."""
        # Mock quality assessor
        mock_assessor = MagicMock()
        mock_assessor.assess_checkpoint_quality.return_value = {
            "clip_score": 0.8,
            "diversity_score": 0.7,
            "quality_score": 0.75,
        }
        mock_quality_assessor.return_value = mock_assessor

        # Mock model
        mock_model = MagicMock()
        mock_model.return_value.images = [MagicMock()]
        mock_peft_model.from_pretrained.return_value = mock_model
        mock_model_loader.return_value.load_flux2_dev.return_value = (MagicMock(), {})

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "test.safetensors"
            checkpoint_path.write_text("dummy")

            tester = PromptTester(str(checkpoint_path))
            tester.model = mock_model  # Set the model directly for testing

            test_case = PromptTest(
                name="test_basic",
                prompt="A test concept",
                expected_features=["test", "concept"],
                difficulty="easy",
                category="basic",
            )

            result = tester._run_single_test(test_case)

            assert isinstance(result, PromptTestResult)
            assert result.test == test_case
            assert len(result.generated_images) == 1
            assert result.clip_score == 0.8
            assert result.diversity_score == 0.7
            assert result.success_rating == "good"  # Average score is 0.75

    def test_analyze_test_results(self):
        """Test results analysis."""
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "test.safetensors"
            checkpoint_path.write_text("dummy")

            with patch("flux2_lora.evaluation.prompt_testing.QualityAssessor"):
                with patch("flux2_lora.evaluation.prompt_testing.ModelLoader"):
                    tester = PromptTester(str(checkpoint_path))

                    # Create mock results
                    results = [
                        PromptTestResult(
                            test=PromptTest("test1", "prompt1", [], "easy", "basic"),
                            generated_images=[],
                            clip_score=0.9,
                            diversity_score=0.8,
                            adherence_score=0.85,
                            success_rating="excellent",
                        ),
                        PromptTestResult(
                            test=PromptTest("test2", "prompt2", [], "hard", "complexity"),
                            generated_images=[],
                            clip_score=0.4,
                            diversity_score=0.5,
                            adherence_score=0.45,
                            success_rating="poor",
                        ),
                    ]

                    analysis = tester._analyze_test_results(results)

                    assert "overall_performance" in analysis
                    assert "category_performance" in analysis
                    assert "difficulty_performance" in analysis
                    assert analysis["overall_performance"]["average_score"] > 0
                    assert "complexity" in analysis["weaknesses"]

    def test_generate_markdown_report(self):
        """Test markdown report generation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "test.safetensors"
            checkpoint_path.write_text("dummy")

            with patch("flux2_lora.evaluation.prompt_testing.QualityAssessor"):
                with patch("flux2_lora.evaluation.prompt_testing.ModelLoader"):
                    tester = PromptTester(str(checkpoint_path))

                    # Mock results
                    results = {
                        "results": [
                            PromptTestResult(
                                test=PromptTest("test1", "prompt1", [], "easy", "basic"),
                                generated_images=[],
                                clip_score=0.8,
                                diversity_score=0.7,
                                adherence_score=0.75,
                                success_rating="good",
                            )
                        ],
                        "analysis": {
                            "category_performance": {
                                "basic": {"average_score": 0.75, "test_count": 1}
                            },
                            "difficulty_performance": {
                                "easy": {"average_score": 0.75, "test_count": 1}
                            },
                            "strengths": ["basic"],
                            "weaknesses": [],
                            "recommendations": [],
                        },
                        "summary": {
                            "total_tests": 1,
                            "successful_tests": 1,
                            "success_rate": 1.0,
                            "average_score": 0.75,
                            "best_test": "test1",
                            "worst_test": "test1",
                        },
                        "test_suite_info": {
                            "total_tests": 1,
                            "completed_tests": 1,
                            "trigger_word": "test",
                            "checkpoint": str(checkpoint_path),
                        },
                    }

                    with tempfile.TemporaryDirectory() as output_dir:
                        output_path = Path(output_dir) / "test_report.md"
                        report_path = tester.generate_report(results, output_path=str(output_path))

                        assert Path(report_path).exists()

                        with open(report_path, "r") as f:
                            content = f.read()
                            assert "# LoRA Prompt Testing Report" in content
                            assert "test1" in content
                            assert "0.750" in content  # Average score

    def test_determine_success_rating(self):
        """Test success rating determination."""
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "test.safetensors"
            checkpoint_path.write_text("dummy")

            with patch("flux2_lora.evaluation.prompt_testing.QualityAssessor"):
                with patch("flux2_lora.evaluation.prompt_testing.ModelLoader"):
                    tester = PromptTester(str(checkpoint_path))

                    # Test different score combinations
                    assert tester._determine_success_rating(0.9, 0.8, 0.85) == "excellent"
                    assert tester._determine_success_rating(0.7, 0.6, 0.65) == "good"
                    assert tester._determine_success_rating(0.5, 0.4, 0.45) == "fair"
                    assert tester._determine_success_rating(0.2, 0.3, 0.25) == "poor"
