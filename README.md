# Mini Transformer

[![CI](https://github.com/M-Brew/mini-transformer/actions/workflows/ci.yml/badge.svg)](https://github.com/M-Brew/mini-transformer/actions/workflows/ci.yml)

A GPT-style language model written from first principles in PyTorch and trained
on Jane Austen's novels. It covers the whole path from raw text to a tested,
containerized API.

| | |
|---|---|
| **Perplexity on held-out chapters** | **2.96**, against 11.44 for a bigram baseline |
| **Generation on CPU** | up to **4.5× faster** with a KV cache, with identical output |
| **Size and training time** | 3.27M parameters, 12 minutes on an Apple M4 |

The method, experiments and limitations are in [BENCHMARKS.md](BENCHMARKS.md).

A sample, prompted with "She could not help thinking that":

> She could not help thinking that she had till she was in our part, that Emma
> during directly as the lady and his friend and his house, some mind her
> promise was concluded the lover to have spent in family so nearly in avoiding
> him to be acted by night.

It has learned spelling, punctuation and the novels' characters, but not how to
make sense.

## What is implemented

- **Model:** multi-head causal self-attention and Pre-LayerNorm Transformer
  blocks, without PyTorch's built-in attention or Transformer layers
- **Data:** reproducible corpus build, character tokenizer, and a split by whole
  chapters
- **Training:** AdamW, warmup and cosine decay, gradient clipping, and resumable
  checkpoints
- **Evaluation:** every validation character scored once, a bigram baseline, and
  controlled experiments
- **Inference:** greedy, temperature and top-k decoding with a KV cache, tested
  against an uncached reference
- **Serving:** FastAPI with validation, an API key and bounded concurrency, in a
  Docker image

## Quick start

Requires Python 3.11 or later.

```bash
git clone https://github.com/M-Brew/mini-transformer.git
cd mini-transformer

python3 -m venv .venv
source .venv/bin/activate
make install

make prepare     # download and tokenize the novels
make train       # about 12 minutes on an M4; slower without a GPU
make generate
```

Then, as needed:

```bash
make evaluate    # perplexity and bigram comparison, about 8 minutes on an M4
make plot        # loss curve
make benchmark   # KV cache speed
make api         # http://127.0.0.1:8080/docs
make check       # lint and tests; needs no data or model
```

`make` lists every command. For the containerized API, see
[docs/deployment.md](docs/deployment.md).

If `make prepare` fails with `CERTIFICATE_VERIFY_FAILED` on macOS, run
`export SSL_CERT_FILE=/etc/ssl/cert.pem` and try again.

## Documentation

| Document | Contents |
|---|---|
| [BENCHMARKS.md](BENCHMARKS.md) | Results, method and analysis |
| [MODEL_CARD.md](MODEL_CARD.md) | What the model is and is not suitable for |
| [Architecture](docs/architecture.md) | Diagrams, model and modules |
| [Design decisions](docs/decisions.md) | What was chosen, why, and at what cost |
| [Data pipeline](docs/data-pipeline.md) | Split, tokenizer and training examples |
| [Training](docs/training.md) | Settings, checkpoints and reproducibility |
| [Evaluation](docs/evaluation.md) | Metrics and scoring protocol |
| [Inference](docs/inference.md) | Decoding options and the KV cache |
| [Deployment](docs/deployment.md) | Docker, API reference and security |

## Project structure

```text
src/mini_transformer/   model, training, evaluation and inference
service/                HTTP API
scripts/                command-line entry points
configs/                baseline configuration
experiments/            experiment configurations and published results
tests/                  unit and integration tests
docs/                   technical documentation
data/                   dataset documentation (the data itself is not committed)
artifacts/              checkpoints and run output (not committed)
```

## Limitations

- The model is tiny and knows only six novels, so it cannot write coherent
  prose or answer questions.
- Each experiment was run once, with one seed and no separate test set.
- The KV cache stops helping beyond 256 characters.
- The API handles one request at a time and is not hardened for public use.

## License

The code is released under the [MIT License](LICENSE). The novels are in the
public domain; see [data/DATASET.md](data/DATASET.md#license).
