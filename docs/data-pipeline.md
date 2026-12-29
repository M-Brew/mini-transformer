# Data pipeline

`make prepare` runs two steps:

1. [`build_corpus.py`](../scripts/build_corpus.py) downloads Jane Austen's six
   novels, removes everything that is not her text, and writes one corpus with
   a separator after each chapter.
2. [`prepare_data.py`](../scripts/prepare_data.py) splits the chapters, fits the
   tokenizer and saves the token IDs.

[data/DATASET.md](../data/DATASET.md) covers the source, license, cleaning
rules and known limitations of the corpus.

## Split

Every tenth chapter goes to validation: 243 chapters for training and 26 for
validation, drawn from all six novels. Splitting by whole chapters keeps any
passage from appearing on both sides.

## Tokenizer

Each character is one token. The vocabulary is fitted on the training chapters
only and has 90 entries: 89 characters (including the newline and the chapter
separator) and `<unk>` for anything else. No validation character is unknown.

## Training examples

An example is a random 256-character window and the same window shifted by one:

```text
text:    a b c d e
input:   a b c d
target:  b c d e
```

One window therefore gives 256 predictions, each using only earlier characters.

## Using another corpus

Put a UTF-8 text file at `data/raw/corpus.txt` and run only `prepare_data.py`.
Without chapter separators, the last 10% of the text becomes the validation
set, and evaluation treats it as a continuation of the training text.
