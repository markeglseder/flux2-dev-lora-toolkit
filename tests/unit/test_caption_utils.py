"""
Unit tests for caption utilities.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from flux2_lora.data.caption_utils import (
    CaptionUtils,
    CaptionLoadError
)


class TestCaptionUtils:
    """Test caption loading and processing utilities."""
    
    def test_find_image_files(self):
        """Test finding image files in directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create test files
            (temp_path / "image1.jpg").touch()
            (temp_path / "image2.png").touch()
            (temp_path / "image3.JPG").touch()  # Uppercase extension
            (temp_path / "not_image.txt").touch()
            (temp_path / "subdir").mkdir()
            (temp_path / "subdir" / "image4.bmp").touch()
            
            # Should find only image files in root directory
            image_files = CaptionUtils.find_image_files(temp_path)
            assert len(image_files) == 3
            assert all(f.suffix.lower() in CaptionUtils.SUPPORTED_IMAGE_EXTENSIONS for f in image_files)
    
    def test_find_image_files_nonexistent_dir(self):
        """Test error handling for nonexistent directory."""
        with pytest.raises(CaptionLoadError):
            CaptionUtils.find_image_files("/nonexistent/directory")
    
    def test_load_caption_from_txt(self):
        """Test loading caption from .txt file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            image_path = temp_path / "image.jpg"
            image_path.touch()
            
            # Create caption file
            caption_path = temp_path / "image.txt"
            caption_path.write_text("A beautiful sunset over mountains", encoding='utf-8')
            
            caption = CaptionUtils.load_caption_from_txt(image_path)
            assert caption == "A beautiful sunset over mountains"
    
    def test_load_caption_from_txt_missing(self):
        """Test handling missing .txt file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            image_path = temp_path / "image.jpg"
            image_path.touch()
            
            caption = CaptionUtils.load_caption_from_txt(image_path)
            assert caption is None
    
    def test_load_caption_from_caption_file(self):
        """Test loading caption from .caption file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            image_path = temp_path / "image.jpg"
            image_path.touch()
            
            # Create caption file
            caption_path = temp_path / "image.caption"
            caption_path.write_text("A portrait of a woman", encoding='utf-8')
            
            caption = CaptionUtils.load_caption_from_caption_file(image_path)
            assert caption == "A portrait of a woman"
    
    def test_load_caption_from_json_single(self):
        """Test loading caption from JSON file with single entry."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            image_path = temp_path / "image.jpg"
            image_path.touch()
            
            # Create JSON metadata
            json_data = {
                "caption": "A scenic landscape",
                "description": "Mountains and lakes"
            }
            json_path = temp_path / "image.json"
            json_path.write_text(json.dumps(json_data), encoding='utf-8')
            
            caption = CaptionUtils.load_caption_from_json(image_path)
            assert caption == "A scenic landscape"
    
    def test_load_caption_from_json_list(self):
        """Test loading caption from JSON file with list of entries."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            image_path = temp_path / "image.jpg"
            image_path.touch()
            
            # Create JSON list
            json_data = [
                {"filename": "image.jpg", "caption": "A beautiful flower"},
                {"filename": "other.jpg", "caption": "Another image"}
            ]
            json_path = temp_path / "metadata.json"
            json_path.write_text(json.dumps(json_data), encoding='utf-8')
            
            caption = CaptionUtils.load_caption_from_json(image_path, json_path)
            assert caption == "A beautiful flower"
    
    def test_load_caption_from_exif(self):
        """Test loading caption from EXIF data."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            image_path = temp_path / "image.jpg"
            
            # Create image with EXIF data
            image = Image.new('RGB', (100, 100), color='red')
            image.save(image_path)
            
            # Mock EXIF data by patching the method
            exif_mock = {270: "A test image description"}  # 270 is ImageDescription
            with patch('flux2_lora.data.caption_utils.Image.open') as mock_open:
                mock_image = Mock()
                mock_image._getexif.return_value = exif_mock
                mock_open.return_value.__enter__.return_value = mock_image
                
                caption = CaptionUtils.load_caption_from_exif(image_path)
                assert caption == "A test image description"
    
    def test_load_caption_for_image_preferred_sources(self):
        """Test loading caption with preferred source order."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            image_path = temp_path / "image.jpg"
            image_path.touch()
            
            # Create both .txt and .caption files
            (temp_path / "image.txt").write_text("From txt file", encoding='utf-8')
            (temp_path / "image.caption").write_text("From caption file", encoding='utf-8')
            
            # Prefer .caption over .txt
            caption = CaptionUtils.load_caption_for_image(
                image_path, 
                preferred_sources=['caption', 'txt']
            )
            assert caption == "From caption file"
            
            # Prefer .txt over .caption
            caption = CaptionUtils.load_caption_for_image(
                image_path, 
                preferred_sources=['txt', 'caption']
            )
            assert caption == "From txt file"
    
    def test_load_dataset_captions(self):
        """Test loading captions for entire dataset."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create test images and captions
            for i in range(3):
                image_path = temp_path / f"image_{i:03d}.jpg"
                image_path.touch()
                
                caption_path = temp_path / f"image_{i:03d}.txt"
                caption_path.write_text(f"Caption for image {i}", encoding='utf-8')
            
            captions = CaptionUtils.load_dataset_captions(temp_path)
            assert len(captions) == 3
            assert "image_000.jpg" in captions
            assert captions["image_000.jpg"] == "Caption for image 0"
    
    def test_validate_caption(self):
        """Test caption validation."""
        # Valid captions
        assert CaptionUtils.validate_caption("A beautiful sunset") is True
        assert CaptionUtils.validate_caption("Photo of a cat sitting on a windowsill") is True
        
        # Invalid captions
        assert CaptionUtils.validate_caption("") is False
        assert CaptionUtils.validate_caption("Hi") is False  # Too short
        assert CaptionUtils.validate_caption("no caption") is False  # Placeholder
        assert CaptionUtils.validate_caption("aaa aaa aaa aaa aaa") is False  # Too repetitive
    
    def test_clean_caption(self):
        """Test caption cleaning."""
        # Remove extra whitespace
        assert CaptionUtils.clean_caption("  A   beautiful   sunset  ") == "A beautiful sunset"
        
        # Remove common prefixes
        assert CaptionUtils.clean_caption("photo of a beautiful landscape") == "A beautiful landscape"
        assert CaptionUtils.clean_caption("picture of a cat") == "A cat"
        
        # Capitalize first letter
        assert CaptionUtils.clean_caption("a nice photo") == "A nice photo"
        
        # Handle empty input
        assert CaptionUtils.clean_caption("") == ""
        assert CaptionUtils.clean_caption(None) == ""
    
    def test_analyze_caption_statistics(self):
        """Test caption statistics analysis."""
        captions = {
            "image1.jpg": "Short caption",
            "image2.jpg": "This is a medium length caption with some detail",
            "image3.jpg": "A" * 150  # Long caption
        }
        
        stats = CaptionUtils.analyze_caption_statistics(captions)
        
        assert stats['total_captions'] == 3
        assert stats['min_length'] == 13  # "Short caption" length
        assert stats['max_length'] == 150
        assert 10 < stats['avg_length'] < 100
        assert stats['short_captions'] == 0  # No captions <= 10 chars
        assert stats['long_captions'] == 0  # No captions > 200 chars
    
    def test_analyze_caption_statistics_empty(self):
        """Test statistics with empty caption dictionary."""
        stats = CaptionUtils.analyze_caption_statistics({})
        
        assert stats['total_captions'] == 0
        assert stats['avg_length'] == 0
        assert stats['min_length'] == 0
        assert stats['max_length'] == 0