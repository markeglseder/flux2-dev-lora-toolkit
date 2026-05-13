"""`flux2-lora system ...` subcommands: info, gpu, optimize, presets."""

from __future__ import annotations

import typer
from rich.table import Table

from flux2_lora.utils.config_manager import config_manager
from flux2_lora.utils.hardware_utils import hardware_manager

from ._common import console

system_app = typer.Typer(help="System diagnostics and preset listing")


@system_app.command()
def info():
    """Show host, Python, and GPU information."""
    console.print("[bold blue]System information[/bold blue]")
    hardware_manager.print_system_info()


@system_app.command()
def gpu():
    """Show detailed GPU information."""
    console.print("[bold blue]GPU information[/bold blue]")
    hardware_manager.print_gpu_info()


@system_app.command()
def optimize(
    config: str | None = typer.Option(
        None, "--config", "-c",
        help="Configuration file to validate against the current hardware",
        exists=True,
    ),
):
    """Print hardware-specific tuning recommendations."""
    console.print("[bold blue]Hardware optimization[/bold blue]")

    recommendations = hardware_manager.check_h100_optimization()
    if recommendations:
        console.print("[yellow]Recommendations:[/yellow]")
        for rec in recommendations:
            console.print(f"  - {rec}")
    else:
        console.print("[green]System appears optimized for H100[/green]")

    if config:
        try:
            cfg = config_manager.load_config(config)
            optimizations = hardware_manager.optimize_memory_settings(cfg)
            if optimizations:
                console.print("\n[yellow]Configuration optimizations:[/yellow]")
                for key, value in optimizations.items():
                    console.print(f"  - {key}: {value}")
        except Exception as e:
            console.print(f"[red]Error loading config: {e}[/red]")


@system_app.command()
def presets():
    """List the built-in training presets."""
    console.print("[bold blue]Available presets[/bold blue]")

    preset_names = config_manager.list_presets()
    if not preset_names:
        console.print("[yellow]No presets found[/yellow]")
        return

    table = Table()
    table.add_column("Preset", style="cyan")
    table.add_column("Description", style="white")

    descriptions = {
        "character": "People, creatures, and characters (rank=128)",
        "style": "Artistic styles and painting techniques (rank=64)",
        "concept": "Objects, scenes, and abstract concepts (rank=32)",
    }
    for name in preset_names:
        table.add_row(name, descriptions.get(name, "Custom preset"))

    console.print(table)
