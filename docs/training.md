# Training

```bash
make train
python scripts/train.py --resume artifacts/checkpoints/latest.pt
```

Settings are in [configs/baseline.yaml](../configs/baseline.yaml).
To try others, copy that file and run `make train CONFIG=path/to/copy.yaml`.
Tests expect the baseline itself to stay unchanged.

| Setting | Value |
|---|---|
| Objective | Cross-entropy of the next character |
| Optimizer | AdamW, betas 0.9 and 0.95 |
| Weight decay | 0.01 on weight matrices and embeddings; none on biases or LayerNorm |
| Learning rate | Linear warmup to 3e-4 over 500 steps, then cosine decay to 3e-5 |
| Batch | 16 windows of 256 characters |
| Steps | 10,000 (about 11 passes over the training text) |
| Gradient clipping | Global norm 1.0 |
| Dropout | 0.1 |

## Output

Files go to `artifacts/`, or to the folder given with `--output-dir`. A new run
overwrites the previous one.

- `checkpoints/best.pt`: lowest validation loss so far
- `checkpoints/latest.pt`: most recent state, for resuming
- `training_metrics.jsonl`: losses every 250 steps
- `training_summary.json`: final losses, duration and environment

These losses are estimates from 20 random batches. They are good enough to
follow progress, but published scores come from the
[full evaluation](evaluation.md).

## Resuming

A checkpoint stores the model, optimizer, step, best loss and random state.
`max_steps` is the total, not an extra amount, so raise it to extend a finished
run. Doing so also changes the learning-rate schedule.

## Reproducibility

Repeating the baseline on the same machine gave the same losses to about seven
decimal places. Two things can change the numbers:

- **Different hardware or PyTorch versions** round differently.
- **Resuming on a GPU** does not restore the GPU's own random state, so dropout
  differs from an uninterrupted run.

`make report` records the environment and dataset fingerprints. The published
versions are in [experiments/results/](../experiments/results/).
