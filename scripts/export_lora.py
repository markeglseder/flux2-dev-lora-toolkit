#!/usr/bin/env python3
"""Extract a single adapter safetensors file from a training checkpoint.

    python scripts/export_lora.py                   # export the 'best' checkpoint
    python scripts/export_lora.py step_00001800     # export a specific step
    python scripts/export_lora.py --checkpoint-dir ./output/checkpoints --output my_lora.safetensors
"""

import argparse
import shutil
import sys
from pathlib import Path


def export_lora(checkpoint_dir: Path, checkpoint_name: str, output_path: Path) -> None:
    if checkpoint_name == "best":
        best_link = checkpoint_dir / "best"
        if not (best_link.exists() and best_link.is_symlink()):
            raise FileNotFoundError(f"No 'best' symlink under {checkpoint_dir}")
        checkpoint_path = checkpoint_dir / best_link.readlink()
    else:
        checkpoint_path = checkpoint_dir / checkpoint_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    adapter_file = checkpoint_path / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise FileNotFoundError(f"No adapter_model.safetensors in {checkpoint_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(adapter_file, output_path)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Exported {checkpoint_path.name} -> {output_path} ({size_mb:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint_name", nargs="?", default="best")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("./output/checkpoints"))
    parser.add_argument("-o", "--output", type=Path, default=Path("./output/exported_lora.safetensors"))
    args = parser.parse_args()

    try:
        export_lora(args.checkpoint_dir, args.checkpoint_name, args.output)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
