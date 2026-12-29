"""
Compare generation speed with and without the KV cache.

Both modes decode greedily from the same prompts, and the run fails if their
outputs differ.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from statistics import median

import torch

from mini_transformer.config import load_config
from mini_transformer.dataset import load_token_ids
from mini_transformer.inference import TextGenerator, load_trained_generator

# (prompt length, new tokens). The baseline context holds 256 characters, so
# the last two cases spend part or all of their time beyond it.
CASES = ((32, 100), (32, 200), (150, 100), (32, 500), (256, 100))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument(
        "--checkpoint", default="artifacts/checkpoints/best.pt"
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=["cpu", "mps"],
        default=["cpu", "mps"]
        if torch.backends.mps.is_available()
        else ["cpu"],
    )
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/inference_benchmark.json"),
    )

    return parser.parse_args()


def timed(
    generator: TextGenerator, prompt: str, new_tokens: int, use_cache: bool
) -> tuple[float, str]:
    # generate() returns decoded text, so all device work has finished.
    started = time.perf_counter()
    text = generator.generate(
        prompt,
        max_new_tokens=new_tokens,
        do_sample=False,
        use_cache=use_cache,
    )
    return time.perf_counter() - started, text


def main() -> None:
    args = parse_args()

    if args.repetitions <= 0:
        raise ValueError("repetitions must be positive.")

    config = load_config(args.config)
    results = []

    for device in args.devices:
        generator = load_trained_generator(
            config_path=args.config,
            tokenizer_path=Path(config.data.train_path).parent
            / "tokenizer.json",
            checkpoint_path=args.checkpoint,
            device=torch.device(device),
        )
        source = generator.tokenizer.decode(
            load_token_ids(config.data.validation_path)[:1000].tolist()
        )

        for prompt_length, new_tokens in CASES:
            prompt = source[:prompt_length]
            seconds: dict[bool, list[float]] = {False: [], True: []}

            for use_cache in seconds:  # Warm-up, not recorded.
                timed(generator, prompt, 20, use_cache)

            # Alternate the modes so that drift affects both equally.
            for _ in range(args.repetitions):
                texts = []

                for use_cache, durations in seconds.items():
                    duration, text = timed(
                        generator, prompt, new_tokens, use_cache
                    )
                    durations.append(duration)
                    texts.append(text)

                if texts[0] != texts[1]:
                    raise RuntimeError(
                        "Cached and uncached outputs differ on "
                        f"{device} for {(prompt_length, new_tokens)}"
                    )

            uncached = median(seconds[False])
            cached = median(seconds[True])
            result = {
                "device": device,
                "prompt_tokens": prompt_length,
                "new_tokens": new_tokens,
                "uncached_tokens_per_second": round(new_tokens / uncached, 1),
                "cached_tokens_per_second": round(new_tokens / cached, 1),
                "speedup": round(uncached / cached, 2),
                "uncached_seconds": [round(s, 4) for s in seconds[False]],
                "cached_seconds": [round(s, 4) for s in seconds[True]],
            }
            results.append(result)
            print(
                f"{device:>4} | prompt {prompt_length:>3} | "
                f"new {new_tokens:>3} | "
                f"uncached {result['uncached_tokens_per_second']:>7} tok/s | "
                f"cached {result['cached_tokens_per_second']:>7} tok/s | "
                f"{result['speedup']}x"
            )

    report = {
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "checkpoint": str(args.checkpoint),
        "block_size": config.model.block_size,
        "repetitions": args.repetitions,
        "results": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved benchmark to {args.output}")


if __name__ == "__main__":
    main()
