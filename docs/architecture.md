# Architecture

```mermaid
flowchart TD
    A["Project Gutenberg texts"] -->|build_corpus.py| B["Clean corpus, one document per chapter"]
    B -->|prepare_data.py| C["Train and validation tokens"]
    B -->|prepare_data.py| D["Tokenizer, fitted on training text"]
    C -->|train.py| E["Checkpoints"]
    E -->|evaluate.py| F["Perplexity and bigram comparison"]
    E --> G["TextGenerator with KV cache"]
    D --> G
    G --> H["Command line"]
    G --> I["FastAPI service"]
```

## Model

A decoder-only Transformer that predicts the next character.

```mermaid
flowchart LR
    A["Token IDs"] --> B["Token + position embeddings"]
    B --> C["4 x Transformer block"]
    C --> D["LayerNorm"]
    D --> E["Linear"]
    E --> F["Logits over 90 characters"]
```

Each block is Pre-LayerNorm with two residual connections:

```text
x = x + attention(layer_norm(x))
x = x + feed_forward(layer_norm(x))
```

**Attention** projects each position to a query, key and value, split across 4
heads of 64 dimensions:

```text
attention(Q, K, V) = softmax(Q Kᵀ / sqrt(64) + causal_mask) V
```

The causal mask is minus infinity for future positions, so a character can only
be predicted from the ones before it. Dividing by `sqrt(64)` keeps the scores
from growing with head size, which would push the softmax towards one-hot
outputs with tiny gradients.

**The feed-forward network** is two linear layers with a GELU between them and
a hidden size of 4 × 256.

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Typed, validated YAML configuration |
| `tokenizer.py` | Character vocabulary, encoding and decoding |
| `dataset.py` | Document splitting and random training batches |
| `attention.py`, `transformer.py`, `model.py` | The network |
| `training.py`, `checkpoint.py` | Optimizer, schedule, training loop, atomic saves |
| `evaluation.py`, `baselines.py` | Full validation scoring and the bigram model |
| `generation.py` | Sampling, with and without the KV cache |
| `inference.py` | Text in, text out: loads a checkpoint and tokenizer |
| `service/main.py` | HTTP validation, authentication and concurrency |

The model code knows nothing about HTTP. The service depends only on
`TextGenerator`, so its tests can use a stand-in.

## Files on disk

| Data | Format | In Git |
|---|---|---|
| Configuration | YAML | yes |
| Corpus record and published results | JSON, PNG | yes |
| Corpus, tokens, tokenizer | text, PyTorch, JSON | no, rebuilt by `make prepare` |
| Checkpoints and training metrics | PyTorch, JSONL | no |
