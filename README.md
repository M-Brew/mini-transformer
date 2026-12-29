
# Mini Transformer

A small GPT-style decoder-only Transformer implemented from first principles
using PyTorch.

The project explores the complete lifecycle of a small language model:

- Tokenization and dataset preparation
- Causal self-attention and multi-head attention
- Transformer blocks and language modeling
- Training and optimization
- Evaluation and perplexity
- Autoregressive text generation
- KV caching and inference optimization
- Model artifacts and deployment

## Results

The baseline model (3.27M parameters, 12 minutes of training on an Apple M4)
reaches a perplexity of 2.96 on held-out chapters, against 11.44 for a bigram
baseline. See [BENCHMARKS.md](BENCHMARKS.md) for the method, experiments and
limitations.

## Current implementation status

### Phase 1 — Foundation and data pipeline

- [x] Python package structure
- [x] YAML configuration
- [x] Character-level tokenizer
- [x] Training/validation split
- [x] Next-token dataset construction
- [x] Batch generation
- [x] Dataset preparation script
- [x] Unit tests

### Phase 2 — Transformer architecture

- [x] Multi-head causal self-attention
- [x] Pre-LayerNorm Transformer blocks
- [x] GPT language model

### Phase 3 — Training and optimization

- [x] AdamW with warmup and cosine learning-rate decay
- [x] Gradient clipping
- [x] Periodic train/validation loss estimates
- [x] Checkpointing and resume

### Phase 4 — Text generation

- [x] Greedy, temperature and top-k decoding
- [x] Text generation from a trained checkpoint

### Phase 5 — Evaluation and experiments

- [x] Cross-entropy and perplexity over the full validation set
- [x] Bigram baseline
- [x] Controlled architecture and generation experiments
- [x] Loss plots and [benchmark report](BENCHMARKS.md)

### Upcoming

- [ ] Phase 6 — Production inference and deployment (KV cache, API, packaging)

## Requirements

- Python 3.11+
- PyTorch 2.5+
- A compatible development environment

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Prepare the dataset

The training corpus is Jane Austen's six novels from Project Gutenberg
(public domain). See [data/DATASET.md](data/DATASET.md) for its source,
license and preparation.

```bash
python scripts/build_corpus.py --config configs/baseline.yaml
python scripts/prepare_data.py --config configs/baseline.yaml
```

If the download fails with `CERTIFICATE_VERIFY_FAILED` on macOS, point Python
at the system certificates and run the build again:

```bash
export SSL_CERT_FILE=/etc/ssl/cert.pem
```

## Check the model

Optional checks before a full training run:

```bash
python scripts/smoke_test_model.py   # one forward and backward pass
python scripts/overfit_tiny.py       # memorize a tiny sequence
```

The smoke test needs the prepared dataset.

## Train

```bash
python scripts/train.py --config configs/baseline.yaml
```

Training uses the Apple GPU (MPS) when available and the CPU otherwise. Use
`--device cpu` or `--device mps` to choose. Output goes to `artifacts/`:

- `checkpoints/best.pt`: lowest validation loss so far
- `checkpoints/latest.pt`: most recent state, for resuming
- `training_metrics.jsonl`: loss at each evaluation
- `training_summary.json`: final results

A new run overwrites these files. Use `--output-dir` to keep runs separate.

To resume an interrupted run:

```bash
python scripts/train.py --resume artifacts/checkpoints/latest.pt
```

## Generate text

```bash
python scripts/generate.py --prompt "It is a truth" --seed 42
```

This loads `artifacts/checkpoints/best.pt`. Adjust the output with
`--max-new-tokens`, `--temperature`, `--top-k` or `--greedy`. These options
have their own defaults; the `generation` section of the config is not used.

## Evaluate

```bash
python scripts/evaluate.py       # full validation score and bigram baseline
python scripts/plot_metrics.py   # loss curve
```

Evaluation scores all 366,279 validation characters, which takes about 8
minutes for the baseline model on an M4. Results go to `artifacts/`.

## Run experiments

```bash
python scripts/run_experiment.py experiments/configs/layers_2.yaml
```

This trains, evaluates and plots one configuration. Checkpoints go to
`artifacts/runs/<name>/` and measurements to `experiments/results/`. An
existing run is never overwritten.

To compare sampling settings on a trained model:

```bash
python scripts/compare_generation.py
```

## Run tests

```bash
python -m pytest
```

## Lint

```bash
ruff check .
```

## Project structure

- `src/mini_transformer/`: reusable implementation
- `configs/`: experiment configurations
- `scripts/`: command-line entry points
- `data/`: raw and processed datasets
- `tests/`: automated tests
- `experiments/`: experiment configurations and results
- `artifacts/`: checkpoints and metrics (generated, not committed)

## Design philosophy

The initial implementation prioritizes transparency and mathematical
correctness over abstraction and premature optimization.

The model architecture is implemented directly using PyTorch tensor
operations and neural-network primitives. Optimized implementations
are introduced only after establishing a reference implementation.
