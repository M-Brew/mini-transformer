# Model card: Mini Transformer (baseline)

A 3.27M-parameter language model that continues text in the style of Jane
Austen, one character at a time. It was built for learning and demonstration.

## Model

| Property | Value |
|---|---|
| Architecture | Decoder-only Transformer, Pre-LayerNorm, GELU |
| Layers / heads / embedding size | 4 / 4 / 256 |
| Context length | 256 characters |
| Positions | Learned, absolute |
| Tokenizer | Character-level, 90 tokens |
| Parameters | 3,271,168 |

## Training

| Property | Value |
|---|---|
| Data | Jane Austen's six novels, public domain ([details](data/DATASET.md)) |
| Training / validation | 3,639,772 / 366,279 characters |
| Optimizer | AdamW, linear warmup and cosine decay |
| Steps | 10,000 with batch size 16 |
| Hardware and time | Apple M4 GPU, 11 min 49 s |
| Seed | 42 |

The exact configuration, environment and dataset fingerprints are in
[configs/baseline.yaml](configs/baseline.yaml) and
[experiments/results/](experiments/results/).

## Evaluation

| Model | Validation cross-entropy | Perplexity |
|---|---:|---:|
| Bigram baseline | 2.4367 | 11.44 |
| This model | 1.0850 | 2.96 |

Scores are for held-out chapters of the same novels. See
[BENCHMARKS.md](BENCHMARKS.md) for the method and limitations.

## Intended use

- Studying how Transformers, training and KV caching work
- Small text-generation experiments
- Demonstrating an end-to-end machine-learning workflow

It is not an assistant. It cannot follow instructions, answer questions or
state facts, and it should not be used for any decision that matters.

## Limitations

- Text is fluent in spelling and punctuation, but does not make sense from one
  sentence to the next.
- Greedy decoding gets stuck repeating a phrase.
- It knows only the characters in the training text. Straight quotes, for
  example, are not among them.
- It reflects the language and social attitudes of early nineteenth-century
  English novels, including their views on class, gender and marriage.

## Availability

The trained checkpoint is not published. `make prepare` and `make train`
recreate it.
