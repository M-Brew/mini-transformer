# Design decisions

## Character-level tokens

A 90-entry vocabulary needs no tokenizer library and is easy to inspect. The
cost is reach: 256 tokens cover only about 45 words, so the model rarely sees
more than a few sentences at once.

## Attention written by hand

PyTorch's built-in attention would be faster. Writing out the projections, mask
and softmax was the purpose of the project, and it made adding a KV cache a
small change.

## Pre-LayerNorm

Normalizing before each sublayer leaves the residual path untouched, which
generally makes training more stable than the original Post-LayerNorm design.

## Learned position embeddings

They are simple and work well at a fixed length. The cost appears in inference:
the KV cache cannot be reused once the window slides
([details](inference.md#when-the-context-is-full)). Rotary embeddings would
avoid that, but need retraining.

## Slow reference implementations are kept

Evaluation and generation each have a simple version and a fast one. The simple
versions define what is correct, and tests hold the fast ones to it.

## Whole chapters for validation

A random or contiguous character split is easier, but it can put parts of one
scene on both sides or test on a single novel. Holding out every tenth chapter
avoids both.

## CPU for serving

With the KV cache, the CPU generated text about four to five times faster than
the GPU on an M4 (within the context window). A 3.27M-parameter model gives a
GPU too little work per character.

## One request at a time

Each request holds its own cache and uses every CPU core, so running several at
once would mostly make them compete. Higher throughput would need batching
across requests.

## Models are not in the image

Mounting the checkpoint keeps the image reusable and makes it possible to swap
models without a rebuild.
