"""Command-line interface for the Flux2-dev LoRA training toolkit.

The root Typer app is assembled here from one module per subcommand group.
The exported `app` is wired into both `pyproject.toml` (`flux2-lora` entry
point) and the thin `cli.py` shim at the repository root.
"""

from __future__ import annotations

import logging
from typing import Optional

import typer

from . import training
from .data import data_app
from .evaluation import eval_app
from .system import system_app

app = typer.Typer(
    name="flux2-lora",
    help="Flux2-dev LoRA training toolkit",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


def _version_callback(value: bool) -> None:
    if value:
        from flux2_lora import __version__

        typer.echo(f"flux2-lora {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: bool | None = typer.Option(
        None, "--version", "-v",
        callback=_version_callback,
        help="Show version and exit",
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable verbose logging"),
):
    """Train, evaluate, and inspect LoRA models for FLUX2-dev."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG)


# Register top-level commands (train / resume / optimize) and subcommand groups.
training.register(app)
app.add_typer(eval_app, name="eval")
app.add_typer(data_app, name="data")
app.add_typer(system_app, name="system")


__all__ = ["app"]
