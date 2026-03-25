"""CLI for WildWorld."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich.logging import RichHandler

console = Console()


def setup_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(message)s",
                        handlers=[RichHandler(console=console)])


@click.group()
@click.option("--log-level", default="INFO")
def main(log_level: str) -> None:
    """WildWorld: Action-conditioned world modeling toolkit."""
    setup_logging(log_level)


@main.command()
@click.option("--num-samples", "-n", default=10, type=int)
@click.option("--num-frames", default=200, type=int)
@click.option("--output", "-o", default="data/synthetic", type=str)
def generate(num_samples: int, num_frames: int, output: str) -> None:
    """Generate synthetic demo data."""
    from wildworld.data import SyntheticDataGenerator

    gen = SyntheticDataGenerator()
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(num_samples):
        sample = gen.generate_sample(num_frames=num_frames, sample_id=f"syn_{i:05d}")
        sample.save(out_dir / f"{sample.sample_id}.json")
    console.print(f"[green]Generated {num_samples} samples in {output}[/green]")


@main.command()
@click.option("--input-dir", "-i", required=True, type=click.Path(exists=True))
@click.option("--output-dir", "-o", default="data/filtered")
def filter_data(input_dir: str, output_dir: str) -> None:
    """Apply quality filters to samples."""
    from wildworld.data import DataFilter, Sample

    filt = DataFilter()
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    samples = []
    for f in sorted(in_path.glob("*.json")):
        samples.append(Sample.load(f))

    passed, stats = filt.filter_batch(samples)
    for s in passed:
        s.save(out_path / f"{s.sample_id}.json")

    table = Table(title="Filter Results")
    table.add_column("Metric"); table.add_column("Value")
    table.add_row("Total", str(stats["total"]))
    table.add_row("Passed", str(stats["passed"]))
    for reason, count in stats.get("filtered", {}).items():
        table.add_row(f"Filtered: {reason}", str(count))
    console.print(table)


@main.command()
def demo_eval() -> None:
    """Run evaluation demo on synthetic data."""
    import numpy as np
    from wildworld.data import SyntheticDataGenerator
    from wildworld.evaluation import StateAlignmentScorer, ActionFollowingScorer

    gen = SyntheticDataGenerator()
    sample = gen.generate_sample(num_frames=100)

    # State Alignment demo
    sa = StateAlignmentScorer()
    gt_kps = np.random.randn(100, 17, 2) * 100 + 400
    pred_kps = gt_kps + np.random.randn(100, 17, 2) * 5
    sa_result = sa.compute(gt_kps, pred_kps)

    console.print("\n[bold]State Alignment Results[/bold]")
    for k, v in sa_result.summary().items():
        console.print(f"  {k}: {v:.4f}")

    # Action Following demo
    af = ActionFollowingScorer(mode="rule")
    gt_actions = [f.player_action.triplet for f in sample.frames]
    pred_actions = list(gt_actions)
    # Simulate some mismatches
    for i in range(20, 40):
        pred_actions[i] = (0, 10, 100)
    af_result = af.score_by_action_ids(gt_actions, pred_actions)

    console.print("\n[bold]Action Following Results[/bold]")
    for k, v in af_result.summary().items():
        console.print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
