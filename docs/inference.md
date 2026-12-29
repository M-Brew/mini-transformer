# Inference

```bash
make generate
python scripts/generate.py --prompt "It was " --temperature 0.5 --seed 1
```

| Option | Default | Effect |
|---|---|---|
| `--max-new-tokens` | 200 | Characters to generate |
| `--temperature` | 0.8 | Lower is more predictable, higher more varied |
| `--top-k` | 50 | Sample only from the k likeliest characters |
| `--greedy` | off | Always take the likeliest character |
| `--seed` | random | Repeat the same output |

The command uses these defaults, not the `generation` section of the config.

## KV cache

Without a cache, every new character reprocesses the whole context. Attention
only needs the keys and values of earlier characters, and those do not change,
so each layer stores them:

1. **Prefill:** process the prompt once and store its keys and values.
2. **Decode:** process only the newest character and append to the store.

For the baseline model a full cache takes 2 MiB per sequence: 2 tensors × 4
layers × 4 heads × 256 positions × 64 dimensions × 4 bytes.

## When the context is full

The model has 256 learned positions. Beyond that, the window slides and every
character moves to a new position. The cached values were computed with the old
positions, so they are no longer valid. Generation then drops the cache and
recomputes the window for each character. The output stays correct, but the
speedup ends.

## Checking that it is correct

The uncached generator is kept as the reference. Tests compare logits and
generated text from both, including at and beyond the context limit, and
`make benchmark` fails if their outputs differ. Measured speeds are in
[BENCHMARKS.md](../BENCHMARKS.md#7-inference-speed).
