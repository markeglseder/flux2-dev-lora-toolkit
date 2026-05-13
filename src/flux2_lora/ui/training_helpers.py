"""Shared helpers used by the training tab and other UI components.

Dataset / model-path validation logic lives here so it can be reused from
the optimization and augmentation tabs without dragging in Gradio components.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from .gradio_app import LoRATrainingApp


logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CAPTION_EXTENSIONS = {".txt", ".caption"}

FLUX2_COMPONENTS = ("transformer", "text_encoder", "tokenizer", "vae", "scheduler")
FLUX1_COMPONENTS = (
    "transformer", "text_encoder", "text_encoder_2",
    "tokenizer", "tokenizer_2", "vae", "scheduler",
)


def detect_optimal_dtype() -> str:
    """Pick the best dtype for the current GPU, falling back to float32 on CPU."""
    if not torch.cuda.is_available():
        return "float32"
    try:
        name = torch.cuda.get_device_name(0)
        if "H100" in name or "A100" in name or torch.cuda.is_bf16_supported():
            return "bfloat16"
        return "float16"
    except Exception:
        return "bfloat16"


def validate_dataset_structure(dataset_path: Path) -> dict[str, Any]:
    """Count images and captions; flag obvious problems."""
    try:
        image_files: list[Path] = []
        caption_files: list[Path] = []

        for root, _dirs, files in os.walk(dataset_path):
            for name in files:
                file_path = Path(root) / name
                suffix = file_path.suffix.lower()
                if suffix in IMAGE_EXTENSIONS:
                    image_files.append(file_path)
                elif suffix in CAPTION_EXTENSIONS:
                    caption_files.append(file_path)

        if not image_files:
            return {"valid": False, "error": "No image files found in dataset"}

        caption_ratio = len(caption_files) / len(image_files)
        result: dict[str, Any] = {
            "valid": True,
            "image_count": len(image_files),
            "caption_count": len(caption_files),
            "caption_ratio": caption_ratio,
            "image_extensions": sorted({f.suffix for f in image_files}),
        }
        if caption_ratio < 0.5:
            result["warning"] = (
                f"Only {len(caption_files)} captions for {len(image_files)} images"
            )
        return result

    except Exception as e:
        return {"valid": False, "error": f"Validation failed: {e}"}


def handle_dataset_upload(app: LoRATrainingApp, file_obj) -> tuple[str, Path | None]:
    """Extract an uploaded ZIP into a temp dir and validate it."""
    if not file_obj:
        return "No file uploaded", None

    try:
        temp_dir = Path(tempfile.mkdtemp(prefix="flux2_lora_dataset_"))
        with zipfile.ZipFile(Path(file_obj.name), "r") as zip_ref:
            zip_ref.extractall(temp_dir)

        app.register_uploaded_file(temp_dir, "dataset")

        result = validate_dataset_structure(temp_dir)
        if not result["valid"]:
            shutil.rmtree(temp_dir, ignore_errors=True)
            return f"Invalid dataset: {result['error']}", None

        app.update_training_state("dataset_path", str(temp_dir))
        app.update_training_state("dataset_info", result)
        return (
            f"Dataset uploaded: {result['image_count']} images, "
            f"{result['caption_count']} captions"
        ), temp_dir

    except Exception as e:
        logger.error("Dataset upload failed: %s", e)
        return f"Upload failed: {e}", None


def handle_dataset_path(app: LoRATrainingApp, dataset_path: str) -> tuple[str, Path | None]:
    """Validate a local dataset directory."""
    if not dataset_path or not dataset_path.strip():
        return "No dataset path provided", None

    path = Path(dataset_path.strip())
    if not path.exists():
        return f"Dataset path does not exist: {path}", None
    if not path.is_dir():
        return f"Path is not a directory: {path}", None

    result = validate_dataset_structure(path)
    if not result["valid"]:
        return f"Invalid dataset: {result['error']}", None

    app.update_training_state("dataset_path", str(path))
    app.update_training_state("dataset_info", result)
    return (
        f"Dataset loaded: {result['image_count']} images, "
        f"{result['caption_count']} captions"
    ), path


def handle_model_path(model_path: str) -> str:
    """Confirm a FLUX1/FLUX2 model directory looks complete."""
    if not model_path or not model_path.strip():
        return "Enter model path above"

    path = Path(model_path.strip())
    if not path.exists():
        return "Model path does not exist"
    if not path.is_dir():
        return "Path is not a directory"

    index_file = path / "model_index.json"
    if not index_file.exists():
        return "Missing model_index.json"

    try:
        with index_file.open() as f:
            class_name = json.load(f).get("_class_name", "")
    except json.JSONDecodeError:
        return "Invalid model_index.json"

    if "Flux2" in class_name:
        flux_version, required = "FLUX2", FLUX2_COMPONENTS
    else:
        flux_version, required = "FLUX1", FLUX1_COMPONENTS

    missing = [c for c in required if not (path / c).exists()]
    if missing:
        return f"{flux_version} model missing: {', '.join(missing)}"
    return f"{flux_version} model present"
