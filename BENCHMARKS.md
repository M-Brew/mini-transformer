# Mini Transformer: Evaluation and Benchmarks

A 3.27M-parameter character-level Transformer, trained from scratch on Jane
Austen's novels in 12 minutes on an M4 Mac mini, reaches a **perplexity of
2.96** on held-out chapters. A bigram baseline scores 11.44 on the same text.

| Model | Parameters | Validation cross-entropy | Perplexity | Training time |
|---|---:|---:|---:|---:|
| Bigram baseline | n/a | 2.4367 | 11.44 | n/a |
| 2 layers | 1,691,648 | 1.1435 | 3.14 | 6 min 4 s |
| Context 128 | 3,238,400 | 1.1142 | 3.05 | 5 min 19 s |
| **Baseline** (4 layers, context 256) | 3,271,168 | **1.0850** | **2.96** | 11 min 49 s |

Cross-entropy is in nats per character. Lower is better for both metrics.
Each configuration was trained once, with one seed.

## 1. Environment

| Property | Value |
|---|---|
| Hardware | Apple M4, 16 GB memory |
| Operating system | macOS 26.6.2 |
| Python / PyTorch | 3.14.6 / 2.16.0 |
| Device | MPS (Apple GPU) |
| Corpus | Jane Austen's six novels ([data/DATASET.md](data/DATASET.md)) |
| Tokenizer | Character-level, 90 tokens |
| Training / validation | 3,639,772 / 366,279 characters (243 / 26 chapters) |
| Measured on | 29 December 2026 |

Dataset fingerprints and library versions are recorded in
[dataset.json](experiments/results/dataset.json) and
[environment.json](experiments/results/environment.json).

## 2. Methodology

**Every validation character is scored exactly once.** Each one is predicted
from the characters before it, up to the model's context length.

**Chapters are scored independently.** The validation set is every tenth
chapter, so neighbouring validation chapters are unrelated. Context is reset at
each chapter to the separator that precedes every chapter in training.

**The fast evaluator is checked against a simple one.** A reference
implementation runs one forward pass per character. The batched evaluator gives
every character the same context. Unit tests compare the two, and every run
repeats the check on 1,000 characters with the trained model. The
cross-entropies agreed to within 0.0000001.

**The baseline is a bigram model** with add-one smoothing. It is fitted on the
training text only and scored on the same characters.

**Training is identical across runs:** same data, tokenizer, seed (42),
optimizer, batch size (16) and 10,000 steps. The checkpoint with the lowest
sampled validation loss is the one evaluated. Training time includes the
periodic loss estimates.

Perplexity depends on the tokenizer and corpus. These values cannot be compared
with word-level or subword-level models.

## 3. Training

![Training and validation loss of the baseline model](experiments/results/baseline_loss.png)

- **Convergence:** loss falls quickly until about step 3,000, then slowly. It
  was still improving slightly at the end, although the learning rate had
  decayed to its minimum by then.
- **Generalization:** the final sampled losses are 1.084 (training) and 1.095
  (validation). With a gap this small, there is no sign of overfitting.
- **Stability:** there were no spikes or divergence. The small wobbles come
  from estimating loss on 20 random batches.

The small gap suggests the model is limited by its capacity or training budget,
not by memorization.

## 4. Architecture experiments

### Depth: 2 layers or 4

Halving the depth removes 48% of the parameters and 49% of the training time.
Cross-entropy rises by 0.059 (5.4%), and perplexity goes from 2.96 to 3.14. The
extra layers help, but the first two do most of the work.

### Context length: 128 or 256

Halving the context cuts training time by 55%. Cross-entropy rises by 0.029
(2.7%), and perplexity goes from 2.96 to 3.05.

**This does not isolate the effect of context.** Batch size and step count are
fixed, so the 128-character model also trained on half as much text: about 20
million characters instead of 41 million. Some of the difference may come from
that. A fairer test would double its batch size.

### Not run

Configurations for 6 layers, embedding size 128 and context 512 are in
[experiments/configs/](experiments/configs/), but have not been run.

## 5. Generation experiments

All samples use the baseline checkpoint, the prompt "She could not help
thinking that " and 600 new characters. Sampled settings are averaged over
seeds 1, 2 and 3. Greedy decoding always gives the same output, so it ran once.

| Setting | Temperature | Top-k | Real words | Repeated 4-word phrases | Distinct words | Longest copy |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | n/a | n/a | 99.2% | 70.6% | 16.4% | 20 |
| D1 | 0.5 | 20 | 99.7% | 0.6% | 56.1% | 24 |
| D2 | 0.8 | 20 | 97.9% | 0.0% | 67.5% | 21 |
| D3 | 1.0 | 20 | 95.4% | 0.0% | 74.0% | 22 |
| D4 | 0.8 | 50 | 98.5% | 0.0% | 67.0% | 22 |

*Real words* are words that occur in the training text. *Longest copy* is the
longest passage, in characters, that also appears in the training text.

**Greedy** falls into a loop:

> She could not help thinking that he had been a secret of the same time to be a
> serious sense of the same time to be a serious of the same time to be a serious
> sense of the same time […]

**Temperature 0.5** has almost no invented words, but the sentences do not hold
together:

> She could not help thinking that she was ready with his death of her
> approbation which he was ready to receive the unfortunate conversation of her
> daughters […]

**Temperature 1.0** is the most varied and invents the most words:

> She could not help thinking that share it makes an old settled at her propers
> of place, and except cordial its affections; she could not help wished from
> this vacit […]

- **Temperature** trades spelling for variety: from 0.5 to 1.0, real words fall
  from 99.7% to 95.4% while distinct words rise from 56% to 74%.
- **Top-k** made little difference between 20 and 50. At temperature 0.8, few
  characters beyond the top 20 have a meaningful chance of being picked.
- **Copying** is not a concern in these samples. The longest matches average 24
  characters or fewer, about the length of a common phrase.
- **Coherence** is poor at every setting. The model has learned spelling,
  punctuation, dialogue layout and character names, but not meaning.

## 6. Limitations

- **One seed per configuration.** The runs do not show how much results vary by
  chance, so small differences should be read with caution.
- **No separate test set.** Validation loss also selects the checkpoint, so the
  reported scores may be slightly optimistic.
- **Narrow data.** The validation chapters come from the same six novels as the
  training chapters. The scores say nothing about other authors or modern text.
- **Small generation sample.** Three seeds and one prompt show tendencies, not
  precise rates. Coherence was judged by reading the samples.
- **Slow evaluation.** Scoring the validation set took 7 min 45 s for the
  baseline.
- **Caching stops at the context limit.** Beyond 256 characters, generation
  recomputes the full context for every character (section 7).

## 7. Inference speed

A KV cache stores each layer's keys and values, so generating a character
processes only the newest one instead of the whole context.

| Device | Prompt | New characters | No cache (chars/s) | KV cache (chars/s) | Speedup |
|---|---:|---:|---:|---:|---:|
| CPU | 32 | 100 | 674 | 2,068 | 3.1x |
| CPU | 32 | 200 | 466 | 1,887 | 4.0x |
| CPU | 150 | 100 | 356 | 1,602 | 4.5x |
| CPU | 32 | 500 | 362 | 496 | 1.4x |
| CPU | 256 | 100 | 319 | 319 | 1.0x |
| MPS | 32 | 100 | 283 | 401 | 1.4x |
| MPS | 32 | 200 | 281 | 381 | 1.4x |
| MPS | 150 | 100 | 281 | 414 | 1.5x |
| MPS | 32 | 500 | 376 | 442 | 1.2x |
| MPS | 256 | 100 | 514 | 513 | 1.0x |

Median of three runs after a warm-up, greedy decoding, one sequence at a time,
on the baseline model.

- **The cache does not change the output.** Every benchmark case produced
  identical text with and without it.
- **The gain ends at the context limit.** The model learned a fixed embedding for
  each of its 256 positions. Once the window slides, every character changes
  position, so the cached values are no longer valid. Relative position
  schemes such as rotary embeddings avoid this.
- **The CPU beats the GPU with caching.** Processing one character is too little
  work for a model this small to benefit from the GPU. The API therefore uses
  the CPU by default.

## 8. Conclusions

1. **The Transformer clearly beats the bigram baseline**, with 55% lower
   cross-entropy on the same characters.
2. **The 4-layer, 256-character baseline scored best** of the three models.
3. **The 128-character model is the best value.** It was the fastest to train
   and beat the 2-layer model, although it has almost twice the parameters.
4. **Good prediction is not good writing.** The model with the best score still
   cannot produce a coherent paragraph.
5. **KV caching makes CPU generation 3 to 4.5 times faster** within the context
   window, with identical output.

Next, I would repeat the runs with several seeds, rerun the context experiment
with equal training text, and train the larger configurations, since nothing
here suggests overfitting yet.

## 9. Reproducing

Run `make prepare` as described in the [README](README.md), then:

```bash
python scripts/run_experiment.py experiments/configs/baseline.yaml
python scripts/run_experiment.py experiments/configs/layers_2.yaml
python scripts/run_experiment.py experiments/configs/context_128.yaml

python scripts/compare_generation.py \
  --config experiments/configs/baseline.yaml \
  --checkpoint artifacts/runs/baseline/checkpoints/best.pt \
  --output experiments/results/generation.json

python scripts/benchmark_inference.py \
  --checkpoint artifacts/runs/baseline/checkpoints/best.pt \
  --output experiments/results/inference_benchmark.json
```

Raw measurements and all generated samples are in
[experiments/results/](experiments/results/).
