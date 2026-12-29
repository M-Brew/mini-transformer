"""
Fingerprint the prepared dataset.

Two experiments used the same data if these hashes match. Token files are
hashed by content, because the bytes torch.save writes can differ between
PyTorch versions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mini_transformer.config import load_config
from mini_transformer.dataset import load_token_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/dataset_report.json")
    )
    args = parser.parse_args()

    data = load_config(args.config).data
    processed = Path(data.train_path).parent
    metadata = json.loads((processed / "metadata.json").read_text())

    report = {
        "corpus_sha256": metadata["corpus_sha256"],
        "vocab_size": metadata["vocab_size"],
        "tokenizer_sha256": hashlib.sha256(
            (processed / "tokenizer.json").read_bytes()
        ).hexdigest(),
    }

    for name, path in (
        ("train", data.train_path),
        ("validation", data.validation_path),
    ):
        tokens = load_token_ids(path).numpy().astype("<i8")
        report[name] = {
            "tokens": tokens.size,
            "sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
