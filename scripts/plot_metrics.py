from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot training and validation loss."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("artifacts/training_metrics.jsonl"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/training_loss.png"),
    )

    parser.add_argument("--title", default="Mini Transformer training progress")

    return parser.parse_args()


def load_metrics(path: Path) -> list[dict]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not records:
        raise ValueError(f"No metrics found in {path}")

    steps = [record["step"] for record in records]

    if steps != sorted(set(steps)):
        raise ValueError(
            f"{path} contains more than one training run: "
            "steps are not strictly increasing"
        )

    return records


def main() -> None:
    args = parse_args()
    records = load_metrics(args.input)
    steps = [record["step"] for record in records]

    figure, axes = plt.subplots(figsize=(9, 5), facecolor="white")

    for key, label, color in (
        ("train_loss", "Training", "#257de0"),
        ("validation_loss", "Validation", "#f47230"),
    ):
        axes.plot(
            steps,
            [record[key] for record in records],
            label=label,
            color=color,
            linewidth=2,
        )

    axes.set_title(args.title, loc="left", color="#191919")
    axes.set_xlabel("Training step", color="#666666")
    axes.set_ylabel("Cross-entropy (nats per character)", color="#666666")
    axes.tick_params(colors="#666666", length=0)
    axes.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color("#cccccc")
    axes.legend(frameon=False, labelcolor="#191919")

    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    plt.close(figure)

    print(f"Saved plot to {args.output}")


if __name__ == "__main__":
    main()
