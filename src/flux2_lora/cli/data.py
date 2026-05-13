"""`flux2-lora data ...` subcommands: analyze, validate, augment."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import typer

from ._common import console

data_app = typer.Typer(help="Dataset management and analysis")


@data_app.command()
def analyze(
    dataset: str = typer.Option(
        ..., "--dataset", "-d",
        help="Path to a dataset directory",
        exists=True, file_okay=False, dir_okay=True,
    ),
    output: str | None = typer.Option(None, "--output", "-o"),
):
    """Compute dataset statistics. (Not yet implemented.)"""
    console.print("[bold blue]Analyzing dataset[/bold blue]")
    console.print("[yellow]Dataset analysis not yet implemented[/yellow]")


@data_app.command()
def validate(
    dataset: str = typer.Option(
        ..., "--dataset", "-d",
        exists=True, file_okay=False, dir_okay=True,
    ),
    fix: bool = typer.Option(False, "--fix", help="Attempt to fix common issues"),
):
    """Check the dataset for common structural issues. (Not yet implemented.)"""
    console.print("[bold blue]Validating dataset[/bold blue]")
    console.print("[yellow]Dataset validation not yet implemented[/yellow]")


@data_app.command()
def augment(
    dataset: str = typer.Option(
        ..., "--dataset", "-d",
        help="Source dataset to augment",
        exists=True, file_okay=False, dir_okay=True,
    ),
    output_dir: str = typer.Option(
        "./augmented_dataset", "--output", "-o",
        help="Output directory for augmented dataset",
    ),
    samples: int = typer.Option(
        100, "--samples", "-s",
        help="Number of augmented samples to generate",
        min=10, max=1000,
    ),
    image_augmentations: bool = typer.Option(
        True, "--image-augs/--no-image-augs",
        help="Apply horizontal flips and mild brightness/contrast jitter",
    ),
    text_augmentations: bool = typer.Option(
        True, "--text-augs/--no-text-augs",
        help="Apply synonym replacement on captions",
    ),
    preserve_originals: bool = typer.Option(
        True, "--preserve-originals/--no-preserve-originals",
        help="Copy the original images alongside the augmented ones",
    ),
):
    """Grow a small dataset with light image + caption augmentations."""
    try:
        from PIL import Image

        from flux2_lora.data.augmentation import AugmentationConfig, DatasetAugmenter
        from flux2_lora.data.dataset import LoRADataset

        console.print("[bold blue]Generating augmented dataset[/bold blue]")
        console.print(f"Input: {dataset}")
        console.print(f"Output: {output_dir}")
        console.print(f"Target samples: {samples}")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        if preserve_originals:
            console.print("Copying original dataset...")
            for file_path in Path(dataset).iterdir():
                if file_path.is_file():
                    shutil.copy2(file_path, output_path / file_path.name)

        original_dataset = LoRADataset(dataset)
        console.print(f"Loaded {len(original_dataset)} original samples")

        aug_config = AugmentationConfig(
            enabled=True,
            probability=1.0,
            image_augmentations=(
                {
                    "geometric": {"horizontal_flip": {"enabled": image_augmentations}},
                    "color": {
                        "brightness": {"enabled": image_augmentations, "limit": 0.1},
                        "contrast": {"enabled": image_augmentations, "limit": 0.1},
                    },
                }
                if image_augmentations
                else {}
            ),
            text_augmentations=(
                {
                    "synonym_replacement": {
                        "enabled": text_augmentations,
                        "probability": 0.2,
                        "max_replacements": 2,
                    }
                }
                if text_augmentations
                else {}
            ),
        )

        augmenter = DatasetAugmenter(aug_config)

        generated = 0
        original_count = len(original_dataset) if preserve_originals else 0

        console.print("Generating augmented samples...")
        with console.status("[bold green]Generating augmentations...[/bold green]"):
            for i in range(samples):
                idx = random.randint(0, len(original_dataset) - 1)
                sample = original_dataset[idx]

                image, caption = augmenter.augment_sample(
                    Image.open(sample["image_path"]), sample["caption"]
                )

                aug_name = f"aug_{i:08d}"
                image.save(output_path / f"{aug_name}.jpg", "JPEG", quality=95)
                with open(output_path / f"{aug_name}.txt", "w", encoding="utf-8") as f:
                    f.write(caption)

                generated += 1
                if generated % 10 == 0:
                    console.print(f"  Generated {generated}/{samples} samples...")

        total_samples = original_count + generated
        console.print("\n[bold green]Augmentation complete[/bold green]")
        console.print(f"Original samples: {len(original_dataset)}")
        console.print(f"Generated samples: {generated}")
        console.print(f"Total samples: {total_samples}")
        console.print(f"Output directory: {output_dir}")

        stats = augmenter.get_augmentation_stats()
        if stats.get("image_augmentations"):
            console.print(
                f"Image augmentations enabled: {sum(stats['image_augmentations'].values())}"
            )
        if stats.get("text_augmentations"):
            console.print(
                f"Text augmentations enabled: {stats['text_augmentations']['enabled']}"
            )

    except Exception as e:
        console.print(f"[red]Augmentation failed: {e}[/red]")
        raise typer.Exit(1)
