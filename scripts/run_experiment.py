"""
Train, evaluate and plot one experiment configuration.

Checkpoints and full outputs go to artifacts/runs/<name>/ (not committed).
The measurements and loss curve go to experiments/results/ (committed).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "config",
        type=Path,
        help="For example experiments/configs/layers_2.yaml",
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("experiments/results"),
    )

    return parser.parse_args()


def run(script: str, *arguments: object) -> None:
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(Path(__file__).parent / script),
            *map(str, arguments),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    name = args.config.stem
    run_dir = Path("artifacts/runs") / name

    if run_dir.exists():
        raise SystemExit(
            f"{run_dir} already exists. Move or delete it to run again."
        )

    run("train.py", "--config", args.config, "--output-dir", run_dir)
    run(
        "evaluate.py",
        "--config", args.config,
        "--checkpoint", run_dir / "checkpoints/best.pt",
        "--output", run_dir / "evaluation.json",
        "--verify-tokens", 1000,
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    run(
        "plot_metrics.py",
        "--input", run_dir / "training_metrics.jsonl",
        "--output", args.results_dir / f"{name}_loss.png",
        "--title", f"Training progress: {name}",
    )

    result = {
        "name": name,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "training": json.loads(
            (run_dir / "training_summary.json").read_text()
        ),
        "evaluation": json.loads((run_dir / "evaluation.json").read_text()),
    }

    result_path = args.results_dir / f"{name}.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved results to {result_path}")


if __name__ == "__main__":
    main()
