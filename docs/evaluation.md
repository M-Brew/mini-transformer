# Evaluation

```bash
make evaluate
```

This scores a checkpoint and a bigram baseline on the validation chapters and
writes `artifacts/evaluation.json`. The baseline model takes about 8 minutes on
an M4. Results are in [BENCHMARKS.md](../BENCHMARKS.md).

## Metrics

**Cross-entropy** is the average negative log-probability given to the correct
next character. **Perplexity** is its exponential: a perplexity of 3 is as
uncertain as choosing between 3 equally likely characters. Lower is better.

Perplexity is comparable only with the same tokenizer, text and scoring method.
A character model and a word model cannot be compared this way.

## Protocol

- Every validation character is scored exactly once, using up to 256 preceding
  characters.
- Chapters are scored independently. Each starts from the separator that
  precedes every chapter in training, and never sees text from another chapter.
- A corpus without separators is scored as one stream that continues the
  training text.

## Two implementations

`evaluate_stream_reference` runs the model once per character. It is slow but
easy to verify by reading. `evaluate_stream` groups the same windows into
batches. Tests check that they agree, and `--verify-tokens N` repeats the check
on a trained model.

## Baseline

The bigram model predicts each character from the previous one, using counts
from the training text with add-one smoothing. A Transformer that cannot beat
it has learned nothing from longer context.

## Generated text

`python scripts/compare_generation.py` compares decoding settings with the
checkpoint, prompt and seeds held fixed. It measures invented words, repetition,
variety and copying from the training text. Coherence still has to be judged by
reading the samples.
