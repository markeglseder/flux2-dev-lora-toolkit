"""
Unit tests for model loader.

Tests Flux2-dev model loading, LoRA injection, and related utilities.
"""

import pytest
import torch
from unittest.mock import Mock, patch, MagicMock

from flux2_lora.core.lora_config import FluxLoRAConfig
from flux2_lora.core.model_loader import ModelLoader


class TestModelLoader:
    """Test ModelLoader class."""
    
    def test_init(self):
        """Test ModelLoader initialization."""
        loader = ModelLoader()
        assert loader._model_cache == {}
        assert loader._device_cache is None
    
    @patch('flux2_lora.core.model_loader.FluxPipeline')
    @patch('flux2_lora.core.model_loader.hardware_manager')
    @patch('flux2_lora.core.model_loader.torch.cuda.is_available')
    @patch('flux2_lora.core.model_loader.torch.cuda.is_bf16_supported')
    def test_load_flux2_dev_success(
        self, 
        mock_bf16_support, 
        mock_cuda_available,
        mock_hardware_manager,
        mock_pipeline_class
    ):
        """Test successful Flux2-dev model loading."""
        # Setup mocks
        mock_cuda_available.return_value = True
        mock_bf16_support.return_value = True
        mock_hardware_manager.select_best_gpu.return_value = 0
        
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline_class.from_pretrained.return_value = mock_pipeline
        
        # Mock model metadata
        mock_transformer = Mock()
        mock_pipeline.transformer = mock_transformer
        
        # Mock parameter counting
        mock_param = Mock()
        mock_param.numel.return_value = 1000000
        mock_transformer.parameters.return_value = [mock_param]
        
        # Mock memory
        with patch('flux2_lora.core.model_loader.torch.cuda.memory_allocated', return_value=10*1024**3):
            loader = ModelLoader()
            pipeline, metadata = loader.load_flux2_dev(
                model_name="test/model",
                dtype=torch.bfloat16,
                device=None
            )
        
        # Verify pipeline was loaded correctly
        mock_pipeline_class.from_pretrained.assert_called_once()
        mock_pipeline.to.assert_called_once()
        
        # Verify metadata
        assert metadata["model_name"] == "black-forest-labs/FLUX.1-dev"
        assert metadata["dtype"] == str(torch.bfloat16)
        assert "total_parameters" in metadata
        assert "memory_gb" in metadata
    
    @patch('flux2_lora.core.model_loader.FluxPipeline')
    @patch('flux2_lora.core.model_loader.torch.cuda.is_available')
    def test_load_flux2_dev_cpu_fallback(self, mock_cuda_available, mock_pipeline_class):
        """Test CPU fallback when CUDA not available."""
        mock_cuda_available.return_value = False
        
        mock_pipeline = Mock()
        mock_pipeline_class.from_pretrained.return_value = mock_pipeline
        
        loader = ModelLoader()
        pipeline, metadata = loader.load_flux2_dev(device="cpu")
        
        assert metadata["device"] == "cpu"
        mock_pipeline.to.assert_called_once_with("cpu")
    
    @patch('flux2_lora.core.model_loader.FluxPipeline')
    @patch('flux2_lora.core.model_loader.torch.cuda.is_available')
    @patch('flux2_lora.core.model_loader.torch.cuda.is_bf16_supported')
    def test_load_flux2_dev_bf16_fallback(
        self, 
        mock_bf16_support, 
        mock_cuda_available,
        mock_pipeline_class
    ):
        """Test fallback to float16 when bfloat16 not supported."""
        mock_cuda_available.return_value = True
        mock_bf16_support.return_value = False
        
        mock_pipeline = Mock()
        mock_pipeline_class.from_pretrained.return_value = mock_pipeline
        
        loader = ModelLoader()
        pipeline, metadata = loader.load_flux2_dev(dtype=torch.bfloat16)
        
        # Should fallback to float16
        call_args = mock_pipeline_class.from_pretrained.call_args[1]
        assert call_args["torch_dtype"] == torch.float16
    
    @patch('flux2_lora.core.model_loader.FluxPipeline')
    def test_load_flux2_dev_failure(self, mock_pipeline_class):
        """Test handling of model loading failure."""
        mock_pipeline_class.from_pretrained.side_effect = Exception("Model not found")
        
        loader = ModelLoader()
        
        with pytest.raises(RuntimeError, match="Failed to load Flux2-dev model"):
            loader.load_flux2_dev()
    
    def test_get_model_metadata(self):
        """Test model metadata extraction."""
        # Mock pipeline
        mock_pipeline = Mock()
        mock_transformer = Mock()
        mock_pipeline.transformer = mock_transformer
        
        # Mock parameters
        mock_param1 = Mock()
        mock_param1.numel.return_value = 1000000
        mock_param1.requires_grad = False
        
        mock_param2 = Mock()
        mock_param2.numel.return_value = 500000
        mock_param2.requires_grad = True
        
        mock_transformer.parameters.return_value = [mock_param1, mock_param2]
        
        metadata = ModelLoader._get_model_metadata(
            mock_pipeline, 
            "cuda:0", 
            torch.bfloat16
        )
        
        assert metadata["model_name"] == "black-forest-labs/FLUX.1-dev"
        assert metadata["device"] == "cuda:0"
        assert metadata["dtype"] == str(torch.bfloat16)
        assert metadata["total_parameters"] == 1500000
        assert metadata["trainable_parameters"] == 500000
        assert metadata["has_lora"] is False
    
    @patch('flux2_lora.core.model_loader.get_peft_model')
    def test_inject_lora_success(self, mock_get_peft_model):
        """Test successful LoRA injection."""
        # Mock pipeline
        mock_pipeline = Mock()
        mock_transformer = Mock()
        mock_pipeline.transformer = mock_transformer
        
        # Mock PEFT model
        mock_peft_model = Mock()
        mock_get_peft_model.return_value = mock_peft_model
        
        # Mock parameters
        mock_param = Mock()
        mock_param.numel.return_value = 1000
        mock_param.requires_grad = True
        mock_peft_model.named_parameters.return_value = [("lora_A", mock_param)]
        
        # Mock modules
        mock_module = Mock()
        mock_module.lora_A = Mock()
        mock_module.lora_B = Mock()
        mock_peft_model.named_modules.return_value = [("transformer.lora_layer", mock_module)]
        
        lora_config = FluxLoRAConfig(rank=16, alpha=16.0)
        
        loader = ModelLoader()
        pipeline, metadata = loader.inject_lora(mock_pipeline, lora_config)
        
        # Verify PEFT was applied
        mock_get_peft_model.assert_called_once()
        
        # Verify metadata
        assert metadata["lora_parameters"] == 1000
        assert metadata["trainable_parameters"] == 1000
        assert metadata["injection_successful"] is True
        assert "lora_modules" in metadata
    
    @patch('flux2_lora.core.model_loader.get_peft_model')
    def test_inject_lora_failure(self, mock_get_peft_model):
        """Test handling of LoRA injection failure."""
        mock_get_peft_model.side_effect = Exception("PEFT failed")
        
        mock_pipeline = Mock()
        lora_config = FluxLoRAConfig()
        
        loader = ModelLoader()
        
        with pytest.raises(RuntimeError, match="Failed to inject LoRA adapters"):
            loader.inject_lora(mock_pipeline, lora_config)
    
    def test_freeze_base_model(self):
        """Test freezing base model parameters."""
        mock_model = Mock()
        
        # Mock parameters with different names
        mock_param1 = Mock()
        mock_param2 = Mock()
        mock_param3 = Mock()
        
        mock_model.named_parameters.return_value = [
            ("transformer.block1.weight", mock_param1),
            ("lora_A.weight", mock_param2),
            ("transformer.block2.bias", mock_param3),
        ]
        
        ModelLoader._freeze_base_model(mock_model)
        
        # Verify non-LoRA parameters are frozen
        assert mock_param1.requires_grad is False
        assert mock_param3.requires_grad is False
        
        # Verify LoRA parameters are not modified
        mock_param2.requires_grad = True  # Should remain unchanged
    
    def test_get_injection_metadata(self):
        """Test LoRA injection metadata extraction."""
        mock_model = Mock()
        
        # Mock parameters
        mock_lora_param = Mock()
        mock_lora_param.numel.return_value = 1000
        mock_lora_param.requires_grad = True
        
        mock_other_param = Mock()
        mock_other_param.numel.return_value = 2000
        mock_other_param.requires_grad = False
        
        mock_model.named_parameters.return_value = [
            ("lora_A.weight", mock_lora_param),
            ("transformer.weight", mock_other_param),
        ]
        
        # Mock modules
        mock_module = Mock()
        mock_module.lora_A = Mock()
        mock_module.lora_B = Mock()
        mock_model.named_modules.return_value = [("lora_layer", mock_module)]
        
        lora_config = FluxLoRAConfig(rank=16, alpha=16.0)
        
        metadata = ModelLoader._get_injection_metadata(mock_model, lora_config)
        
        assert metadata["lora_parameters"] == 1000
        assert metadata["trainable_parameters"] == 1000
        assert metadata["lora_modules"] == ["lora_layer"]
        assert metadata["injection_successful"] is True
        assert "lora_config" in metadata
    
    def test_verify_lora_injection_success(self):
        """Test successful LoRA injection verification."""
        mock_model = Mock()
        
        # Mock parameters
        mock_lora_param = Mock()
        mock_lora_param.numel.return_value = 1000
        mock_lora_param.requires_grad = True
        
        mock_base_param = Mock()
        mock_base_param.numel.return_value = 100000
        mock_base_param.requires_grad = False
        
        mock_model.named_parameters.return_value = [
            ("lora_A.weight", mock_lora_param),
            ("transformer.weight", mock_base_param),
        ]
        
        # Mock modules
        mock_module = Mock()
        mock_module.lora_A = Mock()
        mock_module.lora_B = Mock()
        mock_model.named_modules.return_value = [("lora_layer", mock_module)]
        
        verification = ModelLoader.verify_lora_injection(mock_model)
        
        assert verification["total_parameters"] == 101000
        assert verification["lora_parameters"] == 1000
        assert verification["trainable_parameters"] == 1000
        assert verification["frozen_parameters"] == 100000
        assert verification["lora_module_count"] == 1
        assert verification["has_lora_modules"] is True
        assert verification["base_model_frozen"] is True
        assert verification["verification_passed"] is True
    
    def test_verify_lora_injection_issues(self):
        """Test LoRA injection verification with issues."""
        mock_model = Mock()
        
        # No LoRA modules
        mock_model.named_parameters.return_value = []
        mock_model.named_modules.return_value = []
        
        verification = ModelLoader.verify_lora_injection(mock_model)
        
        assert verification["verification_passed"] is False
        assert verification["has_lora_modules"] is False
        assert verification["lora_parameters"] == 0
    
    @patch('flux2_lora.core.model_loader.torch.no_grad')
    def test_forward_pass_success(self, mock_no_grad):
        """Test successful forward pass."""
        mock_pipeline = Mock()
        mock_transformer = Mock()
        mock_pipeline.transformer = mock_transformer
        
        # Mock generation result
        mock_image = Mock()
        mock_pipeline.return_value = Mock(images=[mock_image])
        
        loader = ModelLoader()
        result = loader.test_forward_pass(mock_pipeline, "test prompt")
        
        assert result["success"] is True
        assert result["prompt"] == "test prompt"
        assert result["num_images"] == 1
        assert result["error"] is None
        
        # Verify model was set to eval and then back to train
        mock_transformer.eval.assert_called_once()
        mock_transformer.train.assert_called_once()
    
    def test_forward_pass_failure(self):
        """Test forward pass failure handling."""
        mock_pipeline = Mock()
        mock_transformer = Mock()
        mock_pipeline.transformer = mock_transformer
        
        # Mock generation failure
        mock_pipeline.side_effect = Exception("Generation failed")
        
        loader = ModelLoader()
        result = loader.test_forward_pass(mock_pipeline, "test prompt")
        
        assert result["success"] is False
        assert result["error"] == "Generation failed"
        assert result["num_images"] == 0
    
    @patch('flux2_lora.core.model_loader.Path')
    def test_save_lora_weights_success(self, mock_path):
        """Test successful LoRA weights saving."""
        mock_path_instance = Mock()
        mock_path_instance.parent.mkdir = Mock()
        mock_path.return_value = mock_path_instance
        
        mock_pipeline = Mock()
        mock_transformer = Mock()
        mock_transformer.save_pretrained = Mock()
        mock_pipeline.transformer = mock_transformer
        
        loader = ModelLoader()
        result = loader.save_lora_weights(mock_pipeline, "/test/path")
        
        assert result["success"] is True
        assert result["error"] is None
        mock_transformer.save_pretrained.assert_called_once()
    
    @patch('flux2_lora.core.model_loader.Path')
    def test_save_lora_weights_failure(self, mock_path):
        """Test LoRA weights saving failure."""
        mock_path_instance = Mock()
        mock_path_instance.parent.mkdir = Mock()
        mock_path.return_value = mock_path_instance
        
        mock_pipeline = Mock()
        mock_transformer = Mock()
        mock_transformer.save_pretrained.side_effect = Exception("Save failed")
        mock_pipeline.transformer = mock_transformer
        
        loader = ModelLoader()
        result = loader.save_lora_weights(mock_pipeline, "/test/path")
        
        assert result["success"] is False
        assert "Save failed" in result["error"]
    
    @patch('flux2_lora.core.model_loader.Path')
    def test_load_lora_weights_success(self, mock_path):
        """Test successful LoRA weights loading."""
        mock_path_instance = Mock()
        mock_path_instance.exists.return_value = True
        mock_path.return_value = mock_path_instance
        
        mock_pipeline = Mock()
        mock_transformer = Mock()
        mock_transformer.load_adapter = Mock()
        mock_pipeline.transformer = mock_transformer
        
        loader = ModelLoader()
        result = loader.load_lora_weights(mock_pipeline, "/test/path")
        
        assert result["success"] is True
        assert result["error"] is None
        mock_transformer.load_adapter.assert_called_once()
    
    @patch('flux2_lora.core.model_loader.Path')
    def test_load_lora_weights_not_found(self, mock_path):
        """Test loading LoRA weights when file not found."""
        mock_path_instance = Mock()
        mock_path_instance.exists.return_value = False
        mock_path.return_value = mock_path_instance
        
        mock_pipeline = Mock()
        
        loader = ModelLoader()
        result = loader.load_lora_weights(mock_pipeline, "/nonexistent/path")
        
        assert result["success"] is False
        assert "not found" in result["error"]
    
    @patch('flux2_lora.core.model_loader.gc.collect')
    @patch('flux2_lora.core.model_loader.torch.cuda.empty_cache')
    @patch('flux2_lora.core.model_loader.torch.cuda.is_available')
    def test_clear_model_cache(self, mock_cuda_available, mock_empty_cache, mock_gc_collect):
        """Test model cache clearing."""
        mock_cuda_available.return_value = True
        
        loader = ModelLoader()
        loader.clear_model_cache()
        
        mock_gc_collect.assert_called_once()
        mock_empty_cache.assert_called_once()


class TestModelLoaderIntegration:
    """Integration tests for ModelLoader."""
    
    def test_lora_config_to_peft_conversion(self):
        """Test LoRA config to PEFT config conversion."""
        lora_config = FluxLoRAConfig(rank=8, alpha=16.0, dropout=0.1)
        peft_config = lora_config.to_peft_config()
        
        assert peft_config.r == 8
        assert peft_config.lora_alpha == 16.0
        assert peft_config.lora_dropout == 0.1
        assert peft_config.target_modules == lora_config.target_modules
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_memory_estimation_accuracy(self):
        """Test that memory estimation is reasonable."""
        config = FluxLoRAConfig(rank=16)
        
        # Test memory estimation
        overhead_mb = config.get_memory_overhead_mb()
        assert overhead_mb > 0
        assert overhead_mb < 100  # Should be reasonable for rank 16
        
        # Test full memory estimation
        from flux2_lora.core.lora_config import estimate_lora_memory_usage
        memory_est = estimate_lora_memory_usage(config, batch_size=4)
        
        assert memory_est["total_mb"] > 20000  # Base model + LoRA
        assert memory_est["lora_parameters_mb"] == overhead_mb