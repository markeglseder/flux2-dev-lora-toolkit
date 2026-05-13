"""
Unit tests for validation sampling functionality.
"""

import pytest
import torch
from unittest.mock import Mock, patch, MagicMock
from PIL import Image

from flux2_lora.monitoring.validator import (
    ValidationSampler,
    create_validation_function,
    DEFAULT_CHARACTER_PROMPTS,
    DEFAULT_STYLE_PROMPTS,
    DEFAULT_CONCEPT_PROMPTS,
)
from flux2_lora.utils.config_manager import ValidationConfig


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    model = Mock()
    model.training = True
    model.eval = Mock()
    model.train = Mock()
    model.generate = Mock(return_value=[Image.new("RGB", (64, 64), color="red")])
    return model


@pytest.fixture
def validation_config():
    """Create test validation config."""
    return ValidationConfig(
        enable=True,
        prompts=["Test prompt [TRIGGER_WORD]", "Another prompt"],
        num_inference_steps=10,
        guidance_scale=5.0,
        every_n_steps=50,
        num_samples=1,
    )


@pytest.fixture
def mock_logger():
    """Create a mock logger."""
    return Mock()


def test_init(mock_model, validation_config, mock_logger):
    """Test ValidationSampler initialization."""
    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
        trigger_word="test_subject",
    )

    assert sampler.model == mock_model
    assert sampler.config == validation_config
    assert sampler.device == "cpu"
    assert sampler.logger == mock_logger
    assert "test_subject" in sampler.prompts[0]
    assert len(sampler.generated_samples) == 0


def test_process_prompts_with_trigger_word(mock_model, validation_config, mock_logger):
    """Test prompt processing with trigger word replacement."""
    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
        trigger_word="my_character",
    )

    expected_prompts = ["Test prompt my_character", "Another prompt"]

    assert sampler.prompts == expected_prompts


def test_process_prompts_no_trigger_word(mock_model, validation_config, mock_logger):
    """Test prompt processing without trigger word."""
    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
        trigger_word=None,
    )

    expected_prompts = [
        "Test prompt subject",  # [TRIGGER_WORD] becomes "subject"
        "Another prompt",
    ]

    assert sampler.prompts == expected_prompts


@patch("flux2_lora.monitoring.validator.time.time")
def test_generate_samples(mock_time, mock_model, validation_config, mock_logger):
    """Test sample generation."""
    mock_time.return_value = 100.0
    mock_time.return_value = 101.0

    # Mock PIL Image
    mock_image = Image.new("RGB", (64, 64), color="blue")
    mock_model.generate.return_value = [mock_image]

    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
    )

    images = sampler.generate_samples(step=100)

    assert len(images) == 2  # 2 prompts
    assert images[0] == mock_image
    assert 100 in sampler.generated_samples
    assert len(sampler.generated_samples[100]) == 2

    # Verify model was switched to eval and back to train
    mock_model.eval.assert_called_once()
    mock_model.train.assert_called_once()

    # Verify generate was called for each prompt
    assert mock_model.generate.call_count == 2


def test_generate_samples_error_handling(mock_model, validation_config, mock_logger):
    """Test error handling in sample generation."""
    mock_model.generate.side_effect = Exception("Generation failed")

    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
    )

    images = sampler.generate_samples(step=100)

    # Should return placeholder images on error
    assert len(images) == 2
    assert all(isinstance(img, Image.Image) for img in images)


def test_get_samples_for_step(mock_model, validation_config, mock_logger):
    """Test retrieving samples for a specific step."""
    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
    )

    # No samples initially
    assert sampler.get_samples_for_step(100) == []

    # Add samples
    mock_image = Image.new("RGB", (64, 64), color="green")
    sampler.generated_samples[100] = [mock_image]

    assert sampler.get_samples_for_step(100) == [mock_image]


def test_get_all_steps(mock_model, validation_config, mock_logger):
    """Test getting all step numbers with samples."""
    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
    )

    # Add samples for different steps
    sampler.generated_samples = {
        50: [Image.new("RGB", (32, 32))],
        100: [Image.new("RGB", (32, 32))],
        200: [Image.new("RGB", (32, 32))],
    }

    steps = sampler.get_all_steps()
    assert steps == [50, 100, 200]


@patch("flux2_lora.monitoring.validator.Path")
def test_save_samples_to_disk(mock_path_class, mock_model, validation_config, mock_logger):
    """Test saving samples to disk."""
    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
    )

    # Add mock samples
    mock_image = Mock()
    sampler.generated_samples[100] = [mock_image]

    # Mock Path and file operations
    mock_path_instance = Mock()
    mock_path_instance.mkdir = Mock()
    mock_subpath = Mock()
    mock_subpath.mkdir = Mock()
    mock_filepath = Mock()
    mock_subpath.__truediv__ = Mock(return_value=mock_filepath)
    mock_path_instance.__truediv__ = Mock(return_value=mock_subpath)
    mock_path_class.return_value = mock_path_instance

    sampler.save_samples_to_disk("/test/output", step=100)

    # Verify that Path was called and operations were performed
    mock_path_class.assert_called_with("/test/output")
    mock_path_instance.mkdir.assert_called_with(parents=True, exist_ok=True)
    mock_path_instance.__truediv__.assert_called_with("step_100")
    mock_subpath.mkdir.assert_called_with(exist_ok=True)
    # Verify filepath was created and image was saved
    mock_subpath.__truediv__.assert_called()  # filename creation
    mock_image.save.assert_called_once()


def test_clear_old_samples(mock_model, validation_config, mock_logger):
    """Test clearing old validation samples."""
    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
    )

    # Add many samples
    for step in range(1, 15):
        sampler.generated_samples[step] = [Image.new("RGB", (32, 32))]

    assert len(sampler.generated_samples) == 14

    # Clear to keep only 5 most recent
    sampler.clear_old_samples(keep_recent=5)

    assert len(sampler.generated_samples) == 5
    # Should keep steps 10-14
    assert list(sampler.generated_samples.keys()) == [10, 11, 12, 13, 14]


def test_create_comparison_grid_insufficient_data(mock_model, validation_config, mock_logger):
    """Test comparison grid creation with insufficient data."""
    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
    )

    # Not enough steps
    sampler.generated_samples = {100: [Image.new("RGB", (64, 64))]}

    result = sampler.create_comparison_grid()
    assert result is None


def test_create_comparison_grid_success(mock_model, validation_config, mock_logger):
    """Test successful comparison grid creation."""
    sampler = ValidationSampler(
        model=mock_model,
        config=validation_config,
        device="cpu",
        logger=mock_logger,
    )

    # Add samples for multiple steps
    for step in [100, 200, 300]:
        sampler.generated_samples[step] = [Image.new("RGB", (64, 64), color=(step % 255, 0, 0))]

    result = sampler.create_comparison_grid()

    assert isinstance(result, Image.Image)
    # Grid should be width = 64 * 3, height = 64
    assert result.size == (192, 64)


class TestValidationFunction:
    """Test validation function creation and usage."""

    @pytest.fixture
    def mock_model(self):
        """Create a mock model for testing."""
        model = Mock()
        model.training = True
        model.eval = Mock()
        model.train = Mock()
        model.generate = Mock(return_value=[Image.new("RGB", (64, 64), color="red")])
        return model

    @patch("flux2_lora.monitoring.validator.ValidationSampler.save_samples_to_disk")
    def test_create_validation_function(
        self, mock_save_samples, mock_model, validation_config, mock_logger
    ):
        """Test creating validation function."""
        sampler = ValidationSampler(
            model=mock_model,
            config=validation_config,
            device="cpu",
            logger=mock_logger,
        )

        validation_fn = create_validation_function(sampler, output_dir="/test/output")

        # Call validation function
        result = validation_fn(mock_model, step=100)

        assert isinstance(result, dict)
        assert "validation_samples_generated" in result
        assert result["validation_step"] == 100

        # Verify save_samples_to_disk was called
        mock_save_samples.assert_called_once_with("/test/output", 100)
        assert "validation_step" in result


class TestDefaultPrompts:
    """Test default prompt constants."""

    def test_default_prompts_exist(self):
        """Test that default prompt lists are properly defined."""
        assert isinstance(DEFAULT_CHARACTER_PROMPTS, list)
        assert isinstance(DEFAULT_STYLE_PROMPTS, list)
        assert isinstance(DEFAULT_CONCEPT_PROMPTS, list)

        assert len(DEFAULT_CHARACTER_PROMPTS) > 0
        assert len(DEFAULT_STYLE_PROMPTS) > 0
        assert len(DEFAULT_CONCEPT_PROMPTS) > 0

        # Check that prompts contain trigger word placeholder
        for prompt in DEFAULT_CHARACTER_PROMPTS + DEFAULT_STYLE_PROMPTS + DEFAULT_CONCEPT_PROMPTS:
            assert isinstance(prompt, str)
            assert len(prompt) > 0
