"""`flux2-lora eval ...` subcommands: compare, test, assess, select-best, prompts."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import typer

from ._common import console

eval_app = typer.Typer(help="Evaluate, compare, and test trained checkpoints")


@eval_app.command()
def compare(
    checkpoints: list[str] = typer.Argument(..., help="Checkpoint files to compare"),
    prompts: list[str] | None = typer.Option(
        None, "--prompt", "-p",
        help="Test prompts (repeatable)",
    ),
    output: str = typer.Option(
        "./comparison", "--output", "-o",
        help="Output directory for the comparison report and image grid",
    ),
    steps: int = typer.Option(25, "--steps", "-s", help="Inference steps per sample"),
    guidance_scale: float = typer.Option(7.5, "--guidance-scale", "-g"),
    seed: int | None = typer.Option(42, "--seed", help="Random seed"),
):
    """Render the same prompts through multiple checkpoints and report scores."""
    from flux2_lora.evaluation import CheckpointComparator

    console.print("[bold blue]Comparing checkpoints[/bold blue]")

    if len(checkpoints) < 2:
        console.print("[red]At least 2 checkpoints are required for comparison[/red]")
        raise typer.Exit(1)

    for ckpt in checkpoints:
        if not os.path.exists(ckpt):
            console.print(f"[red]Checkpoint not found: {ckpt}[/red]")
            raise typer.Exit(1)

    try:
        comparator = CheckpointComparator(
            checkpoint_paths=checkpoints,
            test_prompts=prompts,
            output_dir=output,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )

        with console.status("[bold green]Running comparison...[/bold green]"):
            results = comparator.run_full_comparison()

        console.print("[green]Comparison complete[/green]")
        console.print(f"Checkpoints compared: {len(checkpoints)}")
        console.print(f"Test prompts: {len(comparator.test_prompts)}")
        console.print(f"Report saved to: {results['report_path']}")

        console.print("\n[bold]Metrics summary:[/bold]")
        for ckpt_name, metrics in results["metrics"].items():
            clip = metrics.get("clip_score", 0.0)
            div = metrics.get("diversity_score", 0.0)
            console.print(f"  {ckpt_name}: CLIP={clip:.3f}  diversity={div:.3f}")

    except Exception as e:
        console.print(f"[red]Error during comparison: {e}[/red]")
        raise typer.Exit(1)


@eval_app.command()
def test(
    checkpoint: str = typer.Option(..., "--checkpoint", "-c", exists=True),
    prompt: str = typer.Option(..., "--prompt", "-p"),
    output: str = typer.Option("./test_output", "--output", "-o"),
):
    """Quick single-prompt test of a checkpoint. (Not yet implemented.)"""
    console.print("[bold blue]Testing checkpoint[/bold blue]")
    console.print("[yellow]Single-prompt testing not yet implemented - use `eval test-prompts` instead[/yellow]")


@eval_app.command("assess-quality")
def assess_quality(
    checkpoint: str = typer.Option(..., "--checkpoint", "-c", exists=True),
    prompts: list[str] | None = typer.Option(None, "--prompt", "-p"),
    training_data: str | None = typer.Option(
        None, "--training-data", "-t",
        help="Training dataset path (enables overfitting detection)",
        exists=True, file_okay=False, dir_okay=True,
    ),
    output: str = typer.Option(
        "./quality_assessment.json", "--output", "-o",
        help="Output file for the JSON assessment",
    ),
    samples_per_prompt: int = typer.Option(3, "--samples-per-prompt", "-s"),
    steps: int = typer.Option(25, "--steps", help="Inference steps per sample"),
    guidance_scale: float = typer.Option(7.5, "--guidance-scale", "-g"),
):
    """Score a single checkpoint on CLIP, diversity, and overfitting risk."""
    from flux2_lora.evaluation import QualityAssessor

    console.print("[bold blue]Assessing checkpoint quality[/bold blue]")

    training_images = None
    if training_data:
        try:
            from flux2_lora.data.dataset import LoRADataset

            dataset = LoRADataset(training_data)
            training_images = dataset.get_sample_images(max_images=50)
            console.print(
                f"[green]Loaded {len(training_images)} training images for overfitting check[/green]"
            )
        except Exception as e:
            console.print(f"[yellow]Could not load training data: {e}[/yellow]")

    if not prompts:
        prompts = [
            "A portrait of a person with distinctive features",
            "A landscape scene with mountains and water",
            "A detailed close-up of an object",
            "An artistic composition with dramatic lighting",
        ]

    try:
        assessor = QualityAssessor()
        with console.status("[bold green]Assessing quality...[/bold green]"):
            results = assessor.assess_checkpoint_quality(
                checkpoint_path=checkpoint,
                test_prompts=prompts,
                training_images=training_images,
                num_samples_per_prompt=samples_per_prompt,
                generation_kwargs={
                    "num_inference_steps": steps,
                    "guidance_scale": guidance_scale,
                },
            )

        with open(output, "w") as f:
            json.dump(results, f, indent=2, default=str)

        console.print("[green]Quality assessment complete[/green]")
        console.print(f"Results saved to: {output}")
        console.print(f"Quality score: {results.get('quality_score', 0):.3f}")
        console.print(f"CLIP score: {results.get('clip_score', 0):.3f}")
        console.print(f"Diversity score: {results.get('diversity_score', 0):.3f}")
        if "is_overfitting" in results:
            status = "yes" if results["is_overfitting"] else "no"
            console.print(f"Overfitting: {status}")

    except Exception as e:
        console.print(f"[red]Error during quality assessment: {e}[/red]")
        raise typer.Exit(1)


@eval_app.command("select-best")
def select_best(
    checkpoints: list[str] = typer.Argument(..., help="Checkpoint files to evaluate"),
    prompts: list[str] | None = typer.Option(None, "--prompt", "-p"),
    training_data: str | None = typer.Option(
        None, "--training-data", "-t",
        exists=True, file_okay=False, dir_okay=True,
    ),
    quality_weight: float = typer.Option(0.5, "--quality-weight"),
    diversity_weight: float = typer.Option(0.5, "--diversity-weight"),
    overfitting_penalty: float = typer.Option(0.2, "--overfitting-penalty"),
    output: str = typer.Option("./best_checkpoint_selection.json", "--output", "-o"),
    samples_per_prompt: int = typer.Option(2, "--samples-per-prompt"),
):
    """Rank checkpoints by a composite score and pick the best one."""
    from flux2_lora.evaluation import BestCheckpointSelector, QualityAssessor

    console.print("[bold blue]Selecting best checkpoint[/bold blue]")

    if not checkpoints:
        console.print("[red]At least one checkpoint is required[/red]")
        raise typer.Exit(1)

    for ckpt in checkpoints:
        if not os.path.exists(ckpt):
            console.print(f"[red]Checkpoint not found: {ckpt}[/red]")
            raise typer.Exit(1)

    training_images = None
    if training_data:
        try:
            from flux2_lora.data.dataset import LoRADataset

            dataset = LoRADataset(training_data)
            training_images = dataset.get_sample_images(max_images=30)
            console.print(f"[green]Loaded {len(training_images)} training images[/green]")
        except Exception as e:
            console.print(f"[yellow]Could not load training data: {e}[/yellow]")

    if not prompts:
        prompts = [
            "A portrait of a person",
            "A landscape scene",
            "An object in detail",
        ]

    try:
        assessor = QualityAssessor()
        selector = BestCheckpointSelector(
            quality_weight=quality_weight,
            diversity_weight=diversity_weight,
            overfitting_penalty=overfitting_penalty,
        )

        with console.status("[bold green]Evaluating checkpoints...[/bold green]"):
            comparison_results = assessor.compare_checkpoints_quality(
                checkpoint_paths=checkpoints,
                test_prompts=prompts,
                training_images=training_images,
                num_samples_per_prompt=samples_per_prompt,
            )

        with console.status("[bold green]Selecting best checkpoint...[/bold green]"):
            selection_results = selector.select_best_checkpoint(comparison_results, explain=True)

        with open(output, "w") as f:
            json.dump(
                {"selection": selection_results, "comparison": comparison_results},
                f, indent=2, default=str,
            )

        console.print("[green]Best checkpoint selection complete[/green]")
        console.print(f"Selected: {selection_results['selected_checkpoint']}")
        console.print(f"Composite score: {selection_results['composite_score']:.3f}")
        console.print(f"Full results saved to: {output}")

        if "explanation" in selection_results:
            console.print("\n[bold]Explanation:[/bold]")
            console.print(selection_results["explanation"])

    except Exception as e:
        console.print(f"[red]Error during checkpoint selection: {e}[/red]")
        raise typer.Exit(1)


@eval_app.command("test-prompts")
def test_prompts(
    checkpoint: str = typer.Option(..., "--checkpoint", "-c", exists=True),
    concept: str | None = typer.Option(None, "--concept"),
    trigger_word: str | None = typer.Option(None, "--trigger-word"),
    output: str = typer.Option("./prompt_test_report.md", "--output", "-o"),
    format: str = typer.Option("markdown", "--format", help="markdown or html"),
    samples_per_prompt: int = typer.Option(3, "--samples-per-prompt"),
    categories: list[str] | None = typer.Option(
        None, "--category",
        help="basic, positioning, composition, complexity, negative",
    ),
):
    """Run the full prompt-testing suite against a checkpoint and emit a report."""
    from flux2_lora.evaluation import PromptTester

    console.print("[bold blue]Running prompt testing suite[/bold blue]")

    try:
        tester = PromptTester(checkpoint_path=checkpoint, trigger_word=trigger_word)

        with console.status("[bold green]Creating test suite...[/bold green]"):
            test_suite = tester.create_test_suite(concept=concept)

        if categories:
            test_suite = [t for t in test_suite if t.category in categories]

        console.print(f"[green]Created test suite with {len(test_suite)} prompts[/green]")

        category_counts: dict[str, int] = {}
        for t in test_suite:
            category_counts[t.category] = category_counts.get(t.category, 0) + 1
        console.print("Category breakdown:")
        for cat, count in category_counts.items():
            console.print(f"  - {cat}: {count}")

        def progress_callback(current: int, total: int, result) -> None:
            console.print(
                f"[dim]Completed test {current}/{total}: {result.test.name} ({result.success_rating})[/dim]"
            )

        with console.status("[bold green]Running prompt tests...[/bold green]"):
            results = tester.run_test_suite(test_suite, progress_callback=progress_callback)

        with console.status("[bold green]Generating report...[/bold green]"):
            report_path = tester.generate_report(results, output_path=output, format=format)

        summary = results["summary"]
        analysis = results["analysis"]

        console.print("[green]Prompt testing complete[/green]")
        console.print(f"Tests run: {summary.get('total_tests', 0)}")
        console.print(f"Success rate: {summary.get('success_rate', 0):.1%}")
        console.print(f"Average score: {summary.get('average_score', 0):.3f}")
        console.print(f"Report saved to: {report_path}")

        if analysis.get("category_performance"):
            console.print("\n[bold]Best performing categories:[/bold]")
            sorted_cats = sorted(
                analysis["category_performance"].items(),
                key=lambda x: x[1]["average_score"],
                reverse=True,
            )
            for cat, perf in sorted_cats[:3]:
                console.print(f"  - {cat}: {perf['average_score']:.3f}")

        if analysis.get("recommendations"):
            console.print("\n[bold]Recommendations:[/bold]")
            for rec in analysis["recommendations"][:2]:
                console.print(f"  - {rec}")

    except Exception as e:
        console.print(f"[red]Error during prompt testing: {e}[/red]")
        raise typer.Exit(1)


@eval_app.command("test-prompt-interactive")
def test_prompt_interactive(
    checkpoint: str = typer.Option(..., "--checkpoint", "-c", exists=True),
    prompt: str = typer.Option(..., "--prompt", "-p"),
    samples: int = typer.Option(3, "--samples", "-s"),
    output: str = typer.Option("./interactive_test.png", "--output", "-o"),
):
    """Render a single custom prompt through a checkpoint."""
    from flux2_lora.evaluation import PromptTester

    console.print("[bold blue]Testing custom prompt[/bold blue]")

    try:
        tester = PromptTester(checkpoint_path=checkpoint)
        tester.load_checkpoint()

        with console.status("[bold green]Generating image...[/bold green]"):
            with torch.no_grad():
                result = tester.model(
                    prompt=prompt,
                    num_inference_steps=tester.num_inference_steps,
                    guidance_scale=tester.guidance_scale,
                    num_images_per_prompt=samples,
                    height=1024,
                    width=1024,
                )

        result.images[0].save(output)
        console.print(f"[green]Image saved to {output}[/green]")
        console.print(f"Prompt: {prompt}")
        console.print(f"Samples generated: {len(result.images)}")

        if len(result.images) > 1:
            base_path = Path(output)
            for i, img in enumerate(result.images[1:], 1):
                sample_path = base_path.parent / f"{base_path.stem}_sample_{i}{base_path.suffix}"
                img.save(sample_path)
                console.print(f"[dim]Additional sample saved: {sample_path}[/dim]")

    except Exception as e:
        console.print(f"[red]Error during prompt testing: {e}[/red]")
        raise typer.Exit(1)
