"""Shared console + config-summary helpers used across CLI subcommands."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

console = Console()


def print_config_summary(config) -> None:
    """Render a Rich table summarising the active training config."""
    table = Table(title="Training Configuration")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Model", config.model.base_model)
    table.add_row("Data Type", config.model.dtype)
    table.add_row("Device", config.model.device)
    table.add_row("", "")
    table.add_row("LoRA Rank", str(config.lora.rank))
    table.add_row("LoRA Alpha", str(config.lora.alpha))
    table.add_row("LoRA Dropout", str(config.lora.dropout))
    table.add_row("", "")
    table.add_row("Learning Rate", f"{config.training.learning_rate:.2e}")
    table.add_row("Batch Size", str(config.training.batch_size))
    table.add_row("Max Steps", str(config.training.max_steps))
    table.add_row("Gradient Accumulation", str(config.training.gradient_accumulation_steps))
    table.add_row("Optimizer", config.training.optimizer)
    table.add_row("Scheduler", config.training.scheduler)
    table.add_row("", "")
    table.add_row("Dataset", config.data.dataset_path)
    table.add_row("Resolution", f"{config.data.resolution}x{config.data.resolution}")
    table.add_row("Caption Format", config.data.caption_format)
    table.add_row("", "")
    table.add_row("Output Directory", config.output.output_dir)
    table.add_row("Checkpoint Interval", f"Every {config.output.checkpoint_every_n_steps} steps")

    console.print(table)
