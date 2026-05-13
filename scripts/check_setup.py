#!/usr/bin/env python3
"""Sanity-check the environment and (optionally) a FLUX2 model directory.

    python scripts/check_setup.py
    python scripts/check_setup.py /path/to/black-forest-labs/FLUX.2-dev
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def check_python() -> bool:
    print(f"Python: {sys.version.split()[0]}")
    if sys.version_info < (3, 14):
        print("  Python 3.14+ is required.")
        return False
    return True


def check_dependencies() -> bool:
    missing = []
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
    except ImportError:
        missing.append("torch")

    try:
        import diffusers
        print(f"diffusers: {diffusers.__version__}")
    except ImportError:
        missing.append("diffusers")

    try:
        import transformers
        print(f"transformers: {transformers.__version__}")
    except ImportError:
        missing.append("transformers")

    if missing:
        print(f"  Missing packages: {', '.join(missing)}")
        print("  Install with: pip install -e .")
        return False
    return True


def check_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False

    if not torch.cuda.is_available():
        print("CUDA: not available (training will be unusable on CPU)")
        return False

    name = torch.cuda.get_device_name()
    total_gb = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
    print(f"CUDA: {name} ({total_gb} GB)")
    return True


def check_model(model_path: str) -> bool:
    path = Path(model_path)
    if not path.is_dir():
        print(f"Model path not a directory: {model_path}")
        return False

    index_file = path / "model_index.json"
    if not index_file.exists():
        print(f"Missing model_index.json under {model_path}")
        return False

    try:
        with index_file.open() as f:
            class_name = json.load(f).get("_class_name", "")
    except json.JSONDecodeError:
        print(f"Invalid model_index.json: {index_file}")
        return False

    if "Flux2" in class_name:
        version = "FLUX2"
        required = ["transformer", "text_encoder", "tokenizer", "vae", "scheduler"]
    else:
        version = class_name or "unknown"
        required = ["transformer", "text_encoder", "vae", "scheduler"]

    missing = [c for c in required if not (path / c).exists()]
    if missing:
        print(f"{version} model at {path} is missing: {', '.join(missing)}")
        return False

    print(f"{version} model OK: {path}")
    return True


def main() -> int:
    ok = check_python()
    ok &= check_dependencies()
    cuda_ok = check_cuda()

    if len(sys.argv) > 1:
        ok &= check_model(sys.argv[1])

    if not ok:
        return 1
    if not cuda_ok:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
