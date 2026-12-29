# Experiment results

Measurements from each run. See [BENCHMARKS.md](../../BENCHMARKS.md) for the
methodology and analysis.

- `<name>.json`: settings, training summary and full validation scores
- `<name>_loss.png`: training and validation loss
- `generation.json`: every generated sample and its metrics
- `inference_benchmark.json`: generation speed with and without the KV cache
- `dataset.json`, `environment.json`: what the results were measured on

All runs used 10,000 steps, seed 42 and an Apple M4 (MPS). Empty rows have not
been run.

## A: Depth

| Run | Layers | Parameters | Validation CE | Perplexity | Training | Evaluation |
|---|---:|---:|---:|---:|---:|---:|
| `layers_2` | 2 | 1,691,648 | 1.1435 | 3.138 | 364 s | 239 s |
| `baseline` | 4 | 3,271,168 | 1.0850 | 2.959 | 709 s | 465 s |
| `layers_6` | 6 | | | | | |

## B: Embedding dimension

| Run | Embedding | Parameters | Validation CE | Perplexity | Training | Evaluation |
|---|---:|---:|---:|---:|---:|---:|
| `embedding_128` | 128 | | | | | |
| `baseline` | 256 | 3,271,168 | 1.0850 | 2.959 | 709 s | 465 s |

## C: Context length

| Run | Context | Parameters | Validation CE | Perplexity | Training | Evaluation |
|---|---:|---:|---:|---:|---:|---:|
| `context_128` | 128 | 3,238,400 | 1.1142 | 3.047 | 319 s | 206 s |
| `baseline` | 256 | 3,271,168 | 1.0850 | 2.959 | 709 s | 465 s |
| `context_512` | 512 | | | | | |

Batch size is fixed, so a shorter context also means less training text per
step.

## D: Generation settings

| Run | Temperature | Top-k | Repetition | Coherence |
|---|---:|---:|---|---|
| Greedy | n/a | n/a | Severe: loops on one phrase | Poor |
| D1 | 0.5 | 20 | Rare | Poor; almost all real words |
| D2 | 0.8 | 20 | None | Poor; some invented words |
| D3 | 1.0 | 20 | None | Poor; most invented words |
| D4 | 0.8 | 50 | None | Poor; similar to D2 |
