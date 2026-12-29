"""
Compare sampling settings with the checkpoint, prompt, length and seeds fixed.

Metrics are averaged over seeds and computed on the continuation only:

    known_words      share of words that occur in the training text
    repeated_4grams  share of word 4-grams that repeat an earlier one
    distinct_words   distinct words divided by total words
    longest_copy     longest passage copied verbatim from the training text
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean

import torch

from mini_transformer.config import load_config
from mini_transformer.dataset import load_token_ids
from mini_transformer.inference import load_trained_generator

SETTINGS = (
    {"name": "Greedy", "do_sample": False},
    {"name": "D1", "temperature": 0.5, "top_k": 20},
    {"name": "D2", "temperature": 0.8, "top_k": 20},
    {"name": "D3", "temperature": 1.0, "top_k": 20},
    {"name": "D4", "temperature": 0.8, "top_k": 50},
)

WORD = re.compile(r"[^\W\d_]+(?:’[^\W\d_]+)*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument(
        "--checkpoint", default="artifacts/checkpoints/best.pt"
    )
    parser.add_argument(
        "--prompt", default="She could not help thinking that "
    )
    parser.add_argument("--max-new-tokens", type=int, default=600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/generation.json")
    )

    return parser.parse_args()


def words(text: str) -> list[str]:
    return [word.lower() for word in WORD.findall(text)]


def longest_copy(text: str, source: str) -> int:
    """Length of the longest substring of text that occurs in source."""
    best = 0

    for start in range(len(text)):
        while (
            start + best < len(text)
            and text[start : start + best + 1] in source
        ):
            best += 1

    return best


def measure(text: str, training_text: str, known: set[str]) -> dict:
    tokens = words(text)
    ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]

    if not ngrams:
        raise ValueError("Generated text is too short to measure.")

    return {
        "known_words": sum(word in known for word in tokens) / len(tokens),
        "repeated_4grams": 1 - len(set(ngrams)) / len(ngrams),
        "distinct_words": len(set(tokens)) / len(tokens),
        "longest_copy": longest_copy(text, training_text),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    generator = load_trained_generator(
        config_path=args.config,
        tokenizer_path=Path(config.data.train_path).parent / "tokenizer.json",
        checkpoint_path=args.checkpoint,
        device=device,
    )

    training_text = generator.tokenizer.decode(
        load_token_ids(config.data.train_path).tolist()
    )
    known = set(words(training_text))
    runs = []

    for setting in SETTINGS:
        options = {k: v for k, v in setting.items() if k != "name"}
        # Greedy decoding is deterministic, so one seed is enough.
        seeds = args.seeds if options.get("do_sample", True) else [0]

        samples = [
            generator.generate(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                seed=seed,
                **options,
            )
            for seed in seeds
        ]
        measurements = [
            measure(sample[len(args.prompt) :], training_text, known)
            for sample in samples
        ]

        run = {
            **setting,
            "seeds": seeds,
            "metrics": {
                key: round(mean(m[key] for m in measurements), 3)
                for key in measurements[0]
            },
            "samples": samples,
        }
        runs.append(run)

        print(f"\n=== {setting}\n{run['metrics']}\n\n{samples[0]}")

    report = {
        "checkpoint": str(args.checkpoint),
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "runs": runs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved comparison to {args.output}")


if __name__ == "__main__":
    main()
