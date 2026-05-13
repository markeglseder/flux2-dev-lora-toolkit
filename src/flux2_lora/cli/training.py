"""Training-related top-level CLI commands: train, resume, optimize."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import typer
from rich.progress import Progress, SpinnerColumn, TextColumn

from flux2_lora.utils.config_manager import config_manager
from flux2_lora.utils.hardware_utils import hardware_manager

from ._common import console, print_config_summary

logger = logging.getLogger(__name__)


def register(app: typer.Typer) -> None:
    """Attach the train/resume/optimize commands to the root Typer app."""

    @app.command(name="train")
    def train(
        config: str | None = typer.Option(
            None, "--config", "-c",
            help="Path to a YAML configuration file (alternative to --preset)",
            exists=True, file_okay=True, dir_okay=False,
        ),
        dataset: str = typer.Option(
            ..., "--dataset", "-d",
            help="Path to the training dataset directory",
            exists=True, file_okay=False, dir_okay=True,
        ),
        output_dir: str = typer.Option(
            "./output", "--output", "-o",
            help="Output directory for checkpoints, logs and validation samples",
        ),
        resume_from: str | None = typer.Option(
            None, "--resume", "-r",
            help="Resume training from a checkpoint directory",
        ),
        preset: str | None = typer.Option(
            None, "--preset", "-p",
            help="Use a built-in preset: 'character', 'style', or 'concept'",
        ),
        dry_run: bool = typer.Option(
            False, "--dry-run",
            help="Validate the config and dataset without starting training",
        ),
        steps: int | None = typer.Option(
            None, "--steps", "-s",
            help="Override the number of training steps",
        ),
        learning_rate: float | None = typer.Option(
            None, "--lr",
            help="Override the learning rate",
        ),
        batch_size: int | None = typer.Option(
            None, "--batch-size",
            help="Override the batch size (reduce if hitting OOM)",
        ),
        dtype: str | None = typer.Option(
            None, "--dtype",
            help="Override the model dtype: float16, bfloat16, or float32",
        ),
        use_wandb: bool | None = typer.Option(
            None, "--wandb/--no-wandb",
            help="Enable or disable Weights & Biases tracking",
        ),
        force_cpu_loading: bool = typer.Option(
            False, "--force-cpu-loading",
            help="Force the CPU-first loading path (slower but more reliable)",
        ),
        quantize: str | None = typer.Option(
            None, "--quantize",
            help="Quantization mode ('8bit' or '4bit'). Not supported on FLUX2 pipelines yet.",
        ),
        enable_attention_slicing: bool = typer.Option(
            True, "--attention-slicing/--no-attention-slicing",
            help="Slice attention to reduce peak memory (on by default)",
        ),
        enable_vae_slicing: bool = typer.Option(
            True, "--vae-slicing/--no-vae-slicing",
            help="Slice VAE encoding to reduce memory (on by default)",
        ),
        sequential_cpu_offload: bool = typer.Option(
            False, "--sequential-cpu-offload",
            help="Sequentially offload modules to CPU (very slow; last-resort)",
        ),
    ):
        """Train a LoRA adapter on FLUX2-dev.

        Pick a preset or pass a config file, point at a dataset directory,
        and the trainer handles model loading, LoRA injection, validation
        sampling, and checkpointing. Use --dry-run to validate before
        committing to a long run.
        """
        console.print("[bold blue]Starting LoRA training[/bold blue]")

        if not config and not preset:
            console.print("[red]Either --config or --preset must be specified[/red]")
            raise typer.Exit(1)

        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task("Loading configuration...", total=None)

                if preset:
                    base_config = config_manager.get_preset_config(preset)
                    console.print(f"Loaded preset: [green]{preset}[/green]")
                else:
                    base_config = config_manager.load_config(config)
                    console.print(f"Loaded config: [green]{config}[/green]")

                if steps:
                    base_config.training.max_steps = steps
                    console.print(f"Override steps: [green]{steps}[/green]")

                if learning_rate:
                    base_config.training.learning_rate = learning_rate
                    console.print(f"Override learning rate: [green]{learning_rate}[/green]")

                if batch_size:
                    base_config.training.batch_size = batch_size
                    console.print(f"Override batch size: [green]{batch_size}[/green]")

                if dtype:
                    base_config.model.dtype = dtype
                    if dtype == "float16":
                        base_config.training.mixed_precision = "fp16"
                        console.print(f"Override dtype: [green]{dtype}[/green] (mixed_precision -> fp16)")
                        if not batch_size and base_config.training.batch_size > 1:
                            base_config.training.batch_size = 1
                            console.print("[yellow]Reduced batch_size to 1 for float16 on FLUX2[/yellow]")
                    elif dtype == "bfloat16":
                        base_config.training.mixed_precision = "bf16"
                        console.print(f"Override dtype: [green]{dtype}[/green] (mixed_precision -> bf16)")
                        if not batch_size and base_config.training.batch_size > 1:
                            base_config.training.batch_size = 1
                            console.print("[yellow]Reduced batch_size to 1 for FLUX2[/yellow]")
                    elif dtype == "float32":
                        base_config.training.mixed_precision = "no"
                        console.print(f"Override dtype: [green]{dtype}[/green] (mixed_precision -> no)")
                    else:
                        console.print(f"Override dtype: [green]{dtype}[/green]")

                if use_wandb is not None:
                    base_config.logging.wandb = use_wandb
                    console.print(f"Override W&B: [green]{use_wandb}[/green]")

                if quantize:
                    if quantize == "8bit":
                        base_config.memory_optimization.quantization.enabled = True
                        base_config.memory_optimization.quantization.bits = 8
                        console.print("Override quantization: [green]8-bit[/green]")
                    elif quantize == "4bit":
                        base_config.memory_optimization.quantization.enabled = True
                        base_config.memory_optimization.quantization.bits = 4
                        console.print("Override quantization: [green]4-bit[/green]")
                    else:
                        console.print(f"[yellow]Invalid --quantize value: {quantize}[/yellow]")

                base_config.memory_optimization.enable_attention_slicing = enable_attention_slicing
                base_config.memory_optimization.enable_vae_slicing = enable_vae_slicing
                base_config.memory_optimization.sequential_cpu_offload = sequential_cpu_offload

                if not enable_attention_slicing:
                    console.print("Attention slicing: [yellow]disabled[/yellow]")
                if not enable_vae_slicing:
                    console.print("VAE slicing: [yellow]disabled[/yellow]")
                if sequential_cpu_offload:
                    console.print("CPU offload: [yellow]enabled (training will be slow)[/yellow]")

                base_config.data.dataset_path = dataset
                base_config.output.output_dir = output_dir

                progress.update(task, description="Validating configuration...")
                warnings = config_manager.validate_config_values(base_config)
                if warnings:
                    console.print("[yellow]Configuration warnings:[/yellow]")
                    for warning in warnings:
                        console.print(f"  - {warning}")

                progress.update(task, description="Checking system requirements...")
                system_info = hardware_manager.get_system_info()
                if not system_info.cuda_available:
                    console.print("[red]CUDA not available - training requires GPU[/red]")
                    raise typer.Exit(1)
                if not system_info.gpus:
                    console.print("[red]No GPUs detected[/red]")
                    raise typer.Exit(1)

                best_gpu_id = hardware_manager.select_best_gpu(min_memory_mb=24576)
                if best_gpu_id is None:
                    console.print("[red]No suitable GPU found[/red]")
                    raise typer.Exit(1)
                base_config.model.device = f"cuda:{best_gpu_id}"

                optimizations = hardware_manager.optimize_memory_settings(base_config)
                if optimizations:
                    console.print("[yellow]Optimization recommendations:[/yellow]")
                    for key, value in optimizations.items():
                        console.print(f"  - {key}: {value}")
                        if hasattr(base_config.training, key):
                            setattr(base_config.training, key, value)
                        elif hasattr(base_config.data, key):
                            setattr(base_config.data, key, value)

                progress.update(task, description="Validating dataset...")
                if not Path(dataset).exists():
                    console.print(f"[red]Dataset not found: {dataset}[/red]")
                    raise typer.Exit(1)

                from flux2_lora.data.validation import validate_dataset_structure

                validation_result = validate_dataset_structure(
                    dataset, min_images=5, check_captions=True,
                    check_resolution=True, min_resolution=256, verbose=False,
                )

                if not validation_result.valid:
                    console.print("[red]Dataset validation failed:[/red]")
                    for error in validation_result.errors:
                        console.print(f"  - [red]{error}[/red]")
                    if validation_result.warnings:
                        console.print("\n[yellow]Warnings:[/yellow]")
                        for warning in validation_result.warnings:
                            console.print(f"  - [yellow]{warning}[/yellow]")
                    raise typer.Exit(1)

                console.print(f"Dataset validated: [green]{dataset}[/green]")
                console.print(f"  - Total images: {validation_result.image_count}")
                console.print(f"  - Valid pairs: {validation_result.valid_pairs}")
                if validation_result.avg_caption_length > 0:
                    console.print(
                        f"  - Avg caption length: {validation_result.avg_caption_length:.0f} chars"
                    )
                if validation_result.min_resolution and validation_result.max_resolution:
                    console.print(
                        f"  - Resolution range: "
                        f"{validation_result.min_resolution[0]}x{validation_result.min_resolution[1]} to "
                        f"{validation_result.max_resolution[0]}x{validation_result.max_resolution[1]}"
                    )

                if validation_result.warnings:
                    console.print(f"\n[yellow]Warnings ({len(validation_result.warnings)}):[/yellow]")
                    for warning in validation_result.warnings[:5]:
                        console.print(f"  - [yellow]{warning}[/yellow]")
                    if len(validation_result.warnings) > 5:
                        console.print(f"  ... and {len(validation_result.warnings) - 5} more")

                if dry_run:
                    console.print("[green]Dry run completed - configuration is valid[/green]")
                    console.print("\n[bold]Configuration summary:[/bold]")
                    print_config_summary(base_config)
                    raise typer.Exit(0)

                progress.update(task, description="Loading model and dataset...")

                from flux2_lora.core.model_loader import ModelLoader
                from flux2_lora.core.trainer import LoRATrainer
                from flux2_lora.data.dataset import LoRADataset, create_dataloader

                model_loader = ModelLoader()

                quantization_bits = None
                if base_config.memory_optimization.quantization.enabled:
                    quantization_bits = base_config.memory_optimization.quantization.bits

                model, model_metadata = model_loader.load_flux2_dev(
                    model_name=base_config.model.base_model,
                    dtype=getattr(torch, base_config.model.dtype),
                    device=base_config.model.device,
                    cache_dir=base_config.model.cache_dir,
                    torch_compile=base_config.model.torch_compile,
                    attention_implementation=base_config.model.attention_implementation,
                    force_cpu_loading=force_cpu_loading,
                    quantization_bits=quantization_bits,
                    enable_attention_slicing=base_config.memory_optimization.enable_attention_slicing,
                    attention_slice_size=base_config.memory_optimization.attention_slice_size,
                    enable_vae_slicing=base_config.memory_optimization.enable_vae_slicing,
                    enable_vae_tiling=base_config.memory_optimization.enable_vae_tiling,
                    sequential_cpu_offload=base_config.memory_optimization.sequential_cpu_offload,
                )

                from flux2_lora.core.lora_config import FluxLoRAConfig

                lora_config = FluxLoRAConfig(
                    rank=base_config.lora.rank,
                    alpha=base_config.lora.alpha,
                    target_modules=base_config.lora.target_modules,
                    dropout=base_config.lora.dropout,
                )

                model, lora_metadata = ModelLoader.inject_lora(model, lora_config)

                caption_sources = (
                    [base_config.data.caption_format]
                    if base_config.data.caption_format != "auto"
                    else ["txt", "caption", "json", "exif"]
                )

                train_dataset = LoRADataset(
                    data_dir=dataset,
                    resolution=base_config.data.resolution,
                    caption_sources=caption_sources,
                    cache_images=base_config.data.cache_images,
                    validate_captions=base_config.data.validate_captions,
                    augmentation_config=base_config.augmentation.__dict__,
                )

                train_dataloader = create_dataloader(
                    dataset=train_dataset,
                    batch_size=base_config.training.batch_size,
                    num_workers=base_config.data.num_workers,
                    pin_memory=base_config.data.pin_memory,
                    shuffle=True,
                )

                progress.update(task, description="Initializing trainer...")
                trainer = LoRATrainer(model=model, config=base_config, output_dir=output_dir)
                num_steps = base_config.training.max_steps

                progress.update(task, description="Starting training...")
                console.print("\n[bold]Configuration summary:[/bold]")
                print_config_summary(base_config)

                console.print(f"\n[green]Ready to train with {len(system_info.gpus)} GPU(s)[/green]")
                console.print(f"  - Selected GPU: {system_info.gpus[best_gpu_id].name}")
                console.print(f"  - Dataset: {dataset} ({len(train_dataset)} images)")
                console.print(f"  - Output: {output_dir}")
                console.print(f"  - Steps: {num_steps}")
                console.print(f"  - Batch size: {base_config.training.batch_size}")
                console.print(f"  - Learning rate: {base_config.training.learning_rate}")

                console.print("\n[bold blue]Starting LoRA training[/bold blue]")

                training_results = trainer.train(
                    train_dataloader=train_dataloader,
                    num_steps=num_steps,
                    resume_from=resume_from,
                )

                if training_results["success"]:
                    console.print("\n[bold green]Training completed successfully[/bold green]")
                    console.print(f"  - Total steps: {training_results['global_step']}")
                    console.print(f"  - Training time: {training_results['total_time']:.2f}s")
                    console.print(f"  - Steps/sec: {training_results['steps_per_second']:.2f}")
                    console.print(f"  - Best loss: {training_results['best_loss']:.6f}")
                    console.print(f"  - Checkpoints saved: {training_results['checkpoints_saved']}")
                    console.print(f"  - Output directory: {training_results['output_dir']}")
                else:
                    console.print("\n[red]Training failed[/red]")
                    console.print(f"  Error: {training_results.get('error', 'Unknown error')}")
                    raise typer.Exit(1)

        except typer.Exit:
            raise
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)

    @app.command()
    def resume(
        checkpoint: str = typer.Option(
            ..., "--checkpoint", "-c",
            help="Path to a checkpoint directory to resume from",
        ),
        steps: int | None = typer.Option(
            None, "--steps", "-s",
            help="Additional training steps (defaults to continuing to original max_steps)",
        ),
        output_dir: str | None = typer.Option(
            None, "--output", "-o",
            help="Output directory (defaults to the checkpoint's parent)",
        ),
        force_cpu_loading: bool = typer.Option(
            False, "--force-cpu-loading",
            help="Force CPU-first loading to avoid CUDA OOM",
        ),
    ):
        """Resume training from a saved checkpoint directory.

        Expects metadata.json (training state + config), adapter weights, and
        the optimizer state if it was saved during the original run.
        """
        console.print("[bold blue]Resuming training from checkpoint[/bold blue]")

        try:
            checkpoint_path = Path(checkpoint)

            if not checkpoint_path.exists():
                console.print(f"[red]Checkpoint not found: {checkpoint}[/red]")
                raise typer.Exit(1)

            metadata_path = checkpoint_path / "metadata.json"
            if not metadata_path.exists():
                console.print(f"[red]Checkpoint metadata not found: {metadata_path}[/red]")
                raise typer.Exit(1)

            with open(metadata_path) as f:
                checkpoint_data = json.load(f)

            current_step = checkpoint_data.get("step", 0)
            checkpoint_config = checkpoint_data.get("config")
            if not checkpoint_config:
                console.print("[red]Checkpoint does not contain configuration[/red]")
                raise typer.Exit(1)

            console.print(f"Loaded checkpoint from step [green]{current_step}[/green]")
            console.print(f"  - Loss at checkpoint: {checkpoint_data.get('loss', 0):.6f}")

            from flux2_lora.utils.config_manager import Config

            base_config = Config.from_dict(checkpoint_config)

            if steps is not None:
                total_steps = current_step + steps
                console.print(
                    f"Will train [green]{steps}[/green] additional steps (total: {total_steps})"
                )
            else:
                total_steps = base_config.training.max_steps
                remaining = total_steps - current_step
                console.print(
                    f"Continuing to original max_steps: [green]{total_steps}[/green] ({remaining} remaining)"
                )

            if total_steps <= current_step:
                console.print(
                    f"[yellow]Already at or past target steps ({current_step}/{total_steps})[/yellow]"
                )
                raise typer.Exit(0)

            base_config.training.max_steps = total_steps

            resolved_output: Path
            if output_dir is None:
                resolved_output = checkpoint_path.parent.parent
            else:
                resolved_output = Path(output_dir)
            resolved_output.mkdir(parents=True, exist_ok=True)
            console.print(f"Output directory: [green]{resolved_output}[/green]")

            dataset = base_config.data.dataset_path
            if not dataset or not Path(dataset).exists():
                console.print(f"[red]Dataset path from checkpoint not found: {dataset}[/red]")
                raise typer.Exit(1)
            console.print(f"Dataset: [green]{dataset}[/green]")

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task("Setting up training environment...", total=None)

                from flux2_lora.core.model_loader import ModelLoader
                from flux2_lora.core.trainer import LoRATrainer
                from flux2_lora.data.dataset import LoRADataset, create_dataloader

                progress.update(task, description="Loading model...")
                model_loader = ModelLoader()

                quantization_bits = None
                if base_config.memory_optimization.quantization.enabled:
                    quantization_bits = base_config.memory_optimization.quantization.bits

                model, model_metadata = model_loader.load_flux2_dev(
                    model_name=base_config.model.base_model,
                    dtype=getattr(torch, base_config.model.dtype),
                    device=base_config.model.device,
                    cache_dir=base_config.model.cache_dir,
                    torch_compile=base_config.model.torch_compile,
                    attention_implementation=base_config.model.attention_implementation,
                    force_cpu_loading=force_cpu_loading,
                    quantization_bits=quantization_bits,
                    enable_attention_slicing=base_config.memory_optimization.enable_attention_slicing,
                    attention_slice_size=base_config.memory_optimization.attention_slice_size,
                    enable_vae_slicing=base_config.memory_optimization.enable_vae_slicing,
                    enable_vae_tiling=base_config.memory_optimization.enable_vae_tiling,
                    sequential_cpu_offload=base_config.memory_optimization.sequential_cpu_offload,
                )

                progress.update(task, description="Injecting LoRA adapters...")
                from flux2_lora.core.lora_config import FluxLoRAConfig

                lora_config = FluxLoRAConfig(
                    rank=base_config.lora.rank,
                    alpha=base_config.lora.alpha,
                    target_modules=base_config.lora.target_modules,
                    dropout=base_config.lora.dropout,
                )
                model, lora_metadata = ModelLoader.inject_lora(model, lora_config)

                progress.update(task, description="Loading dataset...")
                caption_sources = (
                    [base_config.data.caption_format]
                    if base_config.data.caption_format != "auto"
                    else ["txt", "caption", "json", "exif"]
                )
                train_dataset = LoRADataset(
                    data_dir=dataset,
                    resolution=base_config.data.resolution,
                    caption_sources=caption_sources,
                    cache_images=base_config.data.cache_images,
                    validate_captions=base_config.data.validate_captions,
                    augmentation_config=base_config.augmentation.__dict__,
                )
                train_dataloader = create_dataloader(
                    dataset=train_dataset,
                    batch_size=base_config.training.batch_size,
                    num_workers=base_config.data.num_workers,
                    pin_memory=base_config.data.pin_memory,
                    shuffle=True,
                )

                progress.update(task, description="Initializing trainer...")
                trainer = LoRATrainer(model=model, config=base_config, output_dir=str(resolved_output))
                progress.update(task, description="Ready to resume training...")

            console.print("\n[bold]Resume configuration:[/bold]")
            console.print(f"  - Resuming from step: {current_step}")
            console.print(f"  - Target steps: {total_steps}")
            console.print(f"  - Remaining steps: {total_steps - current_step}")
            console.print(f"  - Dataset: {dataset} ({len(train_dataset)} images)")
            console.print(f"  - Batch size: {base_config.training.batch_size}")
            console.print(f"  - Learning rate: {base_config.training.learning_rate}")
            console.print(f"  - Output: {resolved_output}")

            console.print("\n[bold blue]Resuming training[/bold blue]")
            training_results = trainer.train(
                train_dataloader=train_dataloader,
                num_steps=total_steps,
                resume_from=str(checkpoint_path),
            )

            if training_results["success"]:
                console.print("\n[bold green]Training completed successfully[/bold green]")
                console.print(f"  - Total steps: {training_results['global_step']}")
                console.print(f"  - Training time: {training_results['total_time']:.2f}s")
                console.print(f"  - Steps/sec: {training_results['steps_per_second']:.2f}")
                console.print(f"  - Best loss: {training_results['best_loss']:.6f}")
                console.print(f"  - Checkpoints saved: {training_results['checkpoints_saved']}")
                console.print(f"  - Output directory: {training_results['output_dir']}")
            else:
                console.print("\n[red]Training failed[/red]")

        except typer.Exit:
            raise
        except Exception as e:
            console.print(f"[red]Resume failed: {e}[/red]")
            logger.error("Resume error: %s", e, exc_info=True)
            raise typer.Exit(1)

    @app.command()
    def optimize(
        dataset: str = typer.Option(
            ..., "--dataset", "-d",
            help="Path to the training dataset directory",
            exists=True, file_okay=False, dir_okay=True,
        ),
        output_dir: str = typer.Option(
            "./optimization_results", "--output", "-o",
            help="Output directory for trial results and best config",
        ),
        trials: int = typer.Option(
            50, "--trials", "-t",
            help="Number of Optuna trials to run",
            min=5, max=200,
        ),
        timeout: float | None = typer.Option(
            None, "--timeout",
            help="Optional optimization timeout (hours)",
            min=0.1,
        ),
        study_name: str = typer.Option(
            "flux2_lora_optimization", "--study-name",
            help="Name for the Optuna study",
        ),
        base_model: str = typer.Option(
            "/path/to/black-forest-labs/FLUX.2-dev", "--base-model",
            help="Local path to the FLUX2-dev model directory",
        ),
        max_steps: int = typer.Option(
            500, "--max-steps",
            help="Training steps per trial",
            min=100, max=2000,
        ),
    ):
        """Run an Optuna search over LoRA rank, alpha, learning rate, batch size,
        and gradient accumulation. Writes best_config.yaml plus a per-trial dump
        into the output directory. Budget 10-20h for 50 trials on H100."""
        try:
            from flux2_lora.optimization import create_optimizer

            console.print("[bold blue]Starting hyperparameter optimization[/bold blue]")
            console.print(f"Dataset: {dataset}")
            console.print(f"Trials: {trials}")
            console.print(f"Output: {output_dir}")
            if timeout:
                console.print(f"Timeout: {timeout} hours")

            try:
                import optuna  # noqa: F401
            except ImportError:
                console.print("[red]Optuna is required for hyperparameter optimization[/red]")
                console.print("Install with: pip install -e \".[optimization]\"")
                raise typer.Exit(1)

            optimizer = create_optimizer(
                n_trials=trials,
                dataset_path=dataset,
                output_dir=output_dir,
                timeout_hours=timeout,
                max_steps=max_steps,
            )

            with console.status("[bold green]Running hyperparameter optimization...[/bold green]"):
                results = optimizer.optimize(
                    dataset_path=dataset, base_model=base_model, study_name=study_name
                )

            console.print("\n[bold green]Optimization complete[/bold green]")
            console.print("\n[bold]Best hyperparameters:[/bold]")
            best_params = results["best_params"]
            console.print(f"  - LoRA rank: [cyan]{best_params['rank']}[/cyan]")
            console.print(f"  - LoRA alpha: [cyan]{best_params['alpha']}[/cyan]")
            console.print(f"  - Learning rate: [cyan]{best_params['learning_rate']:.2e}[/cyan]")
            console.print(f"  - Batch size: [cyan]{best_params['batch_size']}[/cyan]")
            console.print(
                f"  - Gradient accumulation: [cyan]{best_params['gradient_accumulation']}[/cyan]"
            )
            console.print(f"  - Quality score: [green]{results['best_score']:.4f}[/green]")

            console.print("\n[bold]Trial statistics:[/bold]")
            console.print(f"  - Total: [cyan]{results['n_trials']}[/cyan]")
            console.print(f"  - Completed: [green]{results['completed_trials']}[/green]")
            console.print(f"  - Pruned: [yellow]{results['pruned_trials']}[/yellow]")
            console.print(f"  - Failed: [red]{results['failed_trials']}[/red]")

            console.print("\n[bold]Output files:[/bold]")
            console.print(f"  - Best config: [cyan]{output_dir}/best_config.yaml[/cyan]")
            console.print(f"  - Summary: [cyan]{output_dir}/optimization_results.json[/cyan]")
            console.print(f"  - Trial data: [cyan]{output_dir}/trials_data.json[/cyan]")

            console.print(
                f"\nRun with the tuned settings: "
                f"[dim]flux2-lora train --config {output_dir}/best_config.yaml[/dim]"
            )

        except typer.Exit:
            raise
        except Exception as e:
            console.print(f"[red]Optimization failed: {e}[/red]")
            raise typer.Exit(1)
