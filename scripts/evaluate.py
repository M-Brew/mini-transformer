from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from mini_transformer.baselines import BigramBaseline
from mini_transformer.checkpoint import load_checkpoint
from mini_transformer.config import (
    load_config,
    resolve_model_vocab_size,
)
from mini_transformer.dataset import DOCUMENT_SEPARATOR, load_token_ids
from mini_transformer.evaluation import (
    evaluate_documents,
    evaluate_stream,
    evaluate_stream_reference,
    split_token_documents,
)
from mini_transformer.model import GPTLanguageModel
from mini_transformer.tokenizer import CharacterTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score a trained model on every validation token."
    )

    parser.add_argument("--config", default="configs/baseline.yaml")

    parser.add_argument(
        "--checkpoint",
        default="artifacts/checkpoints/best.pt",
    )

    parser.add_argument("--output", default="artifacts/evaluation.json")

    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps"],
    )

    parser.add_argument("--batch-size", type=int, default=128)

    parser.add_argument(
        "--verify-tokens",
        type=int,
        default=0,
        help=(
            "Also score this many validation tokens with the slow "
            "one-token-at-a-time evaluator and fail if the results differ."
        ),
    )

    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")

    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available.")

        return torch.device("mps")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def main() -> None:
    args = parse_args()

    device = select_device(args.device)
    config = load_config(args.config)

    tokenizer = CharacterTokenizer.load(
        Path(config.data.train_path).parent / "tokenizer.json"
    )
    train_tokens = load_token_ids(config.data.train_path)
    validation_tokens = load_token_ids(config.data.validation_path)

    model = GPTLanguageModel(
        resolve_model_vocab_size(config.model, tokenizer.vocab_size)
    )
    checkpoint = load_checkpoint(args.checkpoint, model=model)
    model.to(device)

    if DOCUMENT_SEPARATOR in tokenizer.stoi:
        # Documents are independent, so context never crosses between them.
        boundary = torch.tensor(
            tokenizer.encode(f"\n{DOCUMENT_SEPARATOR}\n"),
            dtype=torch.long,
        )
        documents = split_token_documents(validation_tokens, boundary)
        protocol = "independent_documents"
    else:
        # A contiguous split: validation continues the training text.
        boundary = train_tokens[-model.block_size :]
        documents = [validation_tokens]
        protocol = "continuous_stream"

    started = time.perf_counter()
    transformer = evaluate_documents(
        model,
        documents,
        boundary,
        batch_size=args.batch_size,
    )
    evaluation_seconds = time.perf_counter() - started

    if transformer.total_tokens != validation_tokens.numel():
        raise RuntimeError("Not every validation token was scored once.")

    baseline = BigramBaseline(tokenizer.vocab_size)
    baseline.fit(train_tokens)
    bigram = baseline.evaluate(boundary, validation_tokens)

    report = {
        "protocol": f"{protocol}; every validation token scored once",
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint["step"],
        "device": str(device),
        "torch_version": torch.__version__,
        "parameter_count": model.count_parameters(),
        "documents": len(documents),
        "validation_tokens": transformer.total_tokens,
        "evaluation_seconds": round(evaluation_seconds, 1),
        "transformer": asdict(transformer),
        "bigram_baseline": asdict(bigram),
        "transformer_beats_bigram": (
            transformer.cross_entropy < bigram.cross_entropy
        ),
    }

    if args.verify_tokens > 0:
        sample = documents[0][: args.verify_tokens]
        reference = evaluate_stream_reference(model, boundary, sample)
        batched = evaluate_stream(
            model, boundary, sample, batch_size=args.batch_size
        )
        difference = abs(reference.cross_entropy - batched.cross_entropy)

        report["reference_check"] = {
            "tokens": reference.total_tokens,
            "reference_cross_entropy": reference.cross_entropy,
            "batched_cross_entropy": batched.cross_entropy,
        }

        if difference > 1e-4:
            raise RuntimeError(
                f"Evaluators disagree: {report['reference_check']}"
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(report, indent=2))
    print(f"\nSaved evaluation report to {output_path}")


if __name__ == "__main__":
    main()
