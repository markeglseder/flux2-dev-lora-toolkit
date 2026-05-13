"""
Unit tests for LoRA dataset and dataloader.
"""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from PIL import Image

from flux2_lora.data.dataset import (
    LoRADataset,
    DatasetValidationError,
    create_dataloader,
    collate_fn,
    validate_dataset
)


class TestLoRADataset:
    """Test LoRA dataset functionality."""
    
    def create_test_dataset(self, temp_dir, num_images=5, resolution=512):
        """Helper to create test dataset with images and captions."""
        temp_path = Path(temp_dir)
        
        # Create test images and captions
        for i in range(num_images):
            # Create image
            image = Image.new('RGB', (resolution, resolution), color=(i*50, 100, 200))
            image_path = temp_path / f"image_{i:03d}.jpg"
            image.save(image_path)
            
            # Create caption
            caption_path = temp_path / f"image_{i:03d}.txt"
            caption_path.write_text(f"Test image number {i+1} with description", encoding='utf-8')
        
        return temp_path
    
    def test_dataset_initialization(self):
        """Test basic dataset initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.create_test_dataset(temp_dir)
            
            dataset = LoRADataset(temp_dir, resolution=512)
            
            assert len(dataset) == 5
            assert dataset.resolution == 512
            assert dataset.data_dir == Path(temp_dir)
    
    def test_dataset_nonexistent_dir(self):
        """Test error handling for nonexistent directory."""
        with pytest.raises(DatasetValidationError):
            LoRADataset("/nonexistent/directory")
    
    def test_dataset_no_images(self):
        """Test error handling for directory with no images."""
        with tempfile.TemporaryDirectory() as temp_dir:
            with pytest.raises(DatasetValidationError):
                LoRADataset(temp_dir)
    
    def test_dataset_no_valid_captions(self):
        """Test error handling when no valid captions found."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create image but no caption
            image = Image.new('RGB', (512, 512), color='red')
            image_path = temp_path / "image.jpg"
            image.save(image_path)
            
            with pytest.raises(DatasetValidationError):
                LoRADataset(temp_dir)
    
    def test_dataset_getitem(self):
        """Test getting individual items from dataset."""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.create_test_dataset(temp_dir)
            
            dataset = LoRADataset(temp_dir, resolution=512)
            item = dataset[0]
            
            # Check item structure
            assert 'image' in item
            assert 'caption' in item
            assert 'image_path' in item
            assert 'image_name' in item
            
            # Check image tensor
            assert isinstance(item['image'], torch.Tensor)
            assert item['image'].shape == (3, 512, 512)
            assert item['image'].dtype == torch.float32
            
            # Check caption
            assert isinstance(item['caption'], str)
            assert len(item['caption']) > 0
    
    def test_dataset_image_caching(self):
        """Test image caching functionality."""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.create_test_dataset(temp_dir)
            
            dataset = LoRADataset(temp_dir, resolution=512, cache_images=True)
            
            # First access should cache the image
            item1 = dataset[0]
            assert len(dataset.image_cache) == 1
            
            # Second access should use cache
            item2 = dataset[0]
            assert len(dataset.image_cache) == 1
            
            # Items should be identical
            assert torch.equal(item1['image'], item2['image'])
    
    def test_dataset_shuffle_seed(self):
        """Test reproducible shuffling with seed."""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.create_test_dataset(temp_dir, num_images=10)
            
            dataset1 = LoRADataset(temp_dir, resolution=512, shuffle_seed=42)
            dataset2 = LoRADataset(temp_dir, resolution=512, shuffle_seed=42)
            
            # Should have same order
            for i in range(len(dataset1)):
                assert dataset1[i]['image_name'] == dataset2[i]['image_name']
    
    def test_dataset_rgba_conversion(self):
        """Test RGBA image conversion to RGB."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create RGBA image
            image = Image.new('RGBA', (512, 512), (255, 0, 0, 128))
            image_path = temp_path / "rgba_image.png"
            image.save(image_path)
            
            # Create caption
            caption_path = temp_path / "rgba_image.txt"
            caption_path.write_text("RGBA test image", encoding='utf-8')
            
            dataset = LoRADataset(temp_dir, resolution=512)
            item = dataset[0]
            
            # Should be converted to RGB tensor
            assert item['image'].shape == (3, 512, 512)
    
    def test_dataset_grayscale_conversion(self):
        """Test grayscale image conversion to RGB."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create grayscale image
            image = Image.new('L', (512, 512), 128)
            image_path = temp_path / "gray_image.jpg"
            image.save(image_path)
            
            # Create caption
            caption_path = temp_path / "gray_image.txt"
            caption_path.write_text("Grayscale test image", encoding='utf-8')
            
            dataset = LoRADataset(temp_dir, resolution=512)
            item = dataset[0]
            
            # Should be converted to RGB tensor
            assert item['image'].shape == (3, 512, 512)
    
    def test_dataset_get_statistics(self):
        """Test dataset statistics computation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.create_test_dataset(temp_dir, num_images=3, resolution=512)
            
            dataset = LoRADataset(temp_dir, resolution=512)
            stats = dataset.get_statistics()
            
            # Check basic stats
            assert stats['total_images_found'] == 3
            assert stats['valid_pairs'] == 3
            assert stats['invalid_pairs'] == 0
            
            # Check resolution stats
            assert stats['resolution_stats']['min_width'] == 512
            assert stats['resolution_stats']['max_width'] == 512
            assert stats['resolution_stats']['avg_width'] == 512
            
            # Check caption stats
            assert stats['caption_stats']['total_captions'] == 3
            assert stats['caption_stats']['avg_length'] > 0
    
    def test_dataset_get_sample_images(self):
        """Test getting sample images from dataset."""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.create_test_dataset(temp_dir, num_images=5)
            
            dataset = LoRADataset(temp_dir, resolution=512)
            samples = dataset.get_sample_images(num_samples=3)
            
            assert len(samples) == 3
            for sample in samples:
                assert 'image_name' in sample
                assert 'image_path' in sample
                assert 'caption' in sample
                assert 'caption_length' in sample
    
    def test_dataset_caption_validation(self):
        """Test caption validation filtering."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create images with various caption qualities
            test_cases = [
                ("good_image.jpg", "A beautiful landscape with mountains"),
                ("short_image.jpg", "Hi"),  # Too short
                ("empty_image.jpg", ""),  # Empty
                ("placeholder_image.jpg", "no caption"),  # Placeholder
                ("valid_image2.jpg", "Another good caption with enough length")
            ]
            
            for image_name, caption in test_cases:
                # Create image
                image = Image.new('RGB', (512, 512), color='blue')
                image_path = temp_path / image_name
                image.save(image_path)
                
                # Create caption
                caption_path = temp_path / image_name.replace('.jpg', '.txt')
                caption_path.write_text(caption, encoding='utf-8')
            
            dataset = LoRADataset(temp_dir, resolution=512, validate_captions=True)
            
            # Should only have valid captions
            assert len(dataset) == 2  # good_image and valid_image2
    
    def test_dataset_custom_transform(self):
        """Test dataset with custom transform."""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.create_test_dataset(temp_dir)
            
            # Custom transform that returns different size
            custom_transform = lambda img: torch.randn(3, 256, 256)
            
            dataset = LoRADataset(temp_dir, resolution=512, transform=custom_transform)
            item = dataset[0]
            
            assert item['image'].shape == (3, 256, 256)


class TestDataLoader:
    """Test DataLoader creation and functionality."""
    
    def test_create_dataloader(self):
        """Test creating optimized DataLoader."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create simple test dataset
            temp_path = Path(temp_dir)
            image = Image.new('RGB', (512, 512), color='red')
            image_path = temp_path / "test.jpg"
            image.save(image_path)
            caption_path = temp_path / "test.txt"
            caption_path.write_text("Test caption", encoding='utf-8')
            
            dataset = LoRADataset(temp_dir, resolution=512)
            dataloader = create_dataloader(dataset, batch_size=2, num_workers=0)
            
            assert isinstance(dataloader, torch.utils.data.DataLoader)
            assert dataloader.batch_size == 2
            assert dataloader.num_workers == 0
    
    def test_dataloader_iteration(self):
        """Test DataLoader iteration."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test dataset
            temp_path = Path(temp_dir)
            for i in range(3):
                image = Image.new('RGB', (512, 512), color=(i*80, 100, 200))
                image_path = temp_path / f"image_{i}.jpg"
                image.save(image_path)
                caption_path = temp_path / f"image_{i}.txt"
                caption_path.write_text(f"Caption {i}", encoding='utf-8')
            
            dataset = LoRADataset(temp_dir, resolution=512)
            dataloader = create_dataloader(dataset, batch_size=2, num_workers=0)
            
            # Get first batch
            batch = next(iter(dataloader))
            
            assert 'images' in batch
            assert 'captions' in batch
            assert 'image_paths' in batch
            assert 'image_names' in batch
            
            # Check batch shapes
            assert batch['images'].shape[0] <= 2  # Batch size
            assert batch['images'].shape[1] == 3  # RGB channels
            assert batch['images'].shape[2] == 512  # Height
            assert batch['images'].shape[3] == 512  # Width
            
            assert len(batch['captions']) == batch['images'].shape[0]
    
    def test_collate_fn(self):
        """Test custom collate function."""
        # Create mock batch
        batch = [
            {
                'image': torch.randn(3, 512, 512),
                'caption': 'First caption',
                'image_path': '/path/to/image1.jpg',
                'image_name': 'image1.jpg'
            },
            {
                'image': torch.randn(3, 512, 512),
                'caption': 'Second caption',
                'image_path': '/path/to/image2.jpg',
                'image_name': 'image2.jpg'
            }
        ]
        
        result = collate_fn(batch)
        
        assert 'images' in result
        assert 'captions' in result
        assert 'image_paths' in result
        assert 'image_names' in result
        
        # Check tensor stacking
        assert result['images'].shape == (2, 3, 512, 512)
        assert len(result['captions']) == 2
        assert len(result['image_paths']) == 2
        assert len(result['image_names']) == 2


class TestValidateDataset:
    """Test dataset validation functionality."""
    
    def test_validate_dataset_success(self):
        """Test successful dataset validation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create valid dataset
            for i in range(5):
                image = Image.new('RGB', (512, 512), color=(i*50, 100, 200))
                image_path = temp_path / f"image_{i}.jpg"
                image.save(image_path)
                caption_path = temp_path / f"image_{i}.txt"
                caption_path.write_text(f"Good caption for image {i}", encoding='utf-8')
            
            result = validate_dataset(temp_dir, verbose=False)
            
            assert result['dataset'] is not None
            assert result['statistics']['validation']['status'] == 'passed'
            assert len(result['samples']) == 5
            assert result['statistics']['valid_pairs'] == 5
    
    def test_validate_dataset_failure(self):
        """Test dataset validation failure."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Empty directory
            result = validate_dataset(temp_dir, verbose=False)
            
            assert result['dataset'] is None
            assert result['statistics']['validation']['status'] == 'failed'
            assert len(result['statistics']['validation']['errors']) > 0
    
    def test_validate_dataset_warnings(self):
        """Test dataset validation with warnings."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create very small dataset
            image = Image.new('RGB', (512, 512), color='red')
            image_path = temp_path / "image.jpg"
            image.save(image_path)
            caption_path = temp_path / "image.txt"
            caption_path.write_text("A nice photo", encoding='utf-8')  # Short but valid caption
            
            result = validate_dataset(temp_dir, verbose=False)
            
            assert result['dataset'] is not None
            assert result['statistics']['validation']['status'] == 'passed'
            assert len(result['statistics']['validation']['warnings']) > 0