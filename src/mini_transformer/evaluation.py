from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class EvaluationResult:
    total_tokens: int
    total_nll: float
    cross_entropy: float
    perplexity: float

    @classmethod
    def from_nll(cls, total_nll: float, total_tokens: int) -> EvaluationResult:
        if total_tokens <= 0:
            raise ValueError("total_tokens must be positive.")

        cross_entropy = total_nll / total_tokens

        return cls(
            total_tokens=total_tokens,
            total_nll=total_nll,
            cross_entropy=cross_entropy,
            # Avoid an unrepresentable floating-point result.
            perplexity=(
                math.exp(cross_entropy)
                if cross_entropy < 709
                else float("inf")
            ),
        )


def _validate_inputs(
    model: nn.Module,
    context_tokens: Tensor,
    target_tokens: Tensor,
) -> None:
    for name, tokens in (
        ("context_tokens", context_tokens),
        ("target_tokens", target_tokens),
    ):
        if tokens.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional.")

        if tokens.dtype != torch.long:
            raise TypeError(f"{name} must have dtype torch.long.")

        if tokens.numel() == 0:
            raise ValueError(f"{name} cannot be empty.")

        if tokens.min() < 0 or tokens.max() >= model.vocab_size:
            raise ValueError(f"{name} has token IDs outside the vocabulary.")


@torch.inference_mode()
def evaluate_stream_reference(
    model: nn.Module,
    context_tokens: Tensor,
    target_tokens: Tensor,
) -> EvaluationResult:
    """
    Score every target token exactly once, one forward pass per token.

    target_tokens is treated as a continuation of context_tokens. Each target
    is predicted from the final logit of the (up to) block_size tokens that
    precede it.

    This is the correctness-first definition of the metric. It is slow, and
    exists so that evaluate_stream can be verified against it.
    """
    _validate_inputs(model, context_tokens, target_tokens)

    device = next(model.parameters()).device
    tokens = torch.cat([context_tokens, target_tokens]).to(device)

    was_training = model.training
    model.eval()

    total_nll = 0.0

    try:
        for position in range(context_tokens.numel(), tokens.numel()):
            start = max(0, position - model.block_size)
            context = tokens[start:position].unsqueeze(0)

            logits, _ = model(context)

            total_nll += F.cross_entropy(
                logits[:, -1, :],
                tokens[position].view(1),
                reduction="sum",
            ).item()
    finally:
        model.train(was_training)

    return EvaluationResult.from_nll(total_nll, target_tokens.numel())


@torch.inference_mode()
def evaluate_stream(
    model: nn.Module,
    context_tokens: Tensor,
    target_tokens: Tensor,
    *,
    batch_size: int = 128,
) -> EvaluationResult:
    """
    Batched equivalent of evaluate_stream_reference.

    Every target sees exactly the same context as in the reference:

    - Targets with fewer than block_size predecessors are all scored by one
      forward pass over the first window. The model is causal, so the logit at
      each position depends only on the tokens before its target.
    - Every other target gets its own full window, scored from the window's
      final logit. Windows are only grouped into batches.
    """
    _validate_inputs(model, context_tokens, target_tokens)

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    device = next(model.parameters()).device
    block_size = model.block_size

    # Context further back than block_size can never be seen.
    context_tokens = context_tokens[-block_size:]
    first_target = context_tokens.numel()
    tokens = torch.cat([context_tokens, target_tokens]).to(device)

    was_training = model.training
    model.eval()

    total_nll = 0.0

    def nll(logits: Tensor, targets: Tensor) -> float:
        losses = F.cross_entropy(logits, targets, reduction="none")
        # Sum in float64 on the CPU; MPS has no float64 support.
        return losses.cpu().double().sum().item()

    try:
        # First window: logits[i] predicts tokens[i + 1].
        window = tokens[: min(block_size, tokens.numel() - 1)]
        logits, _ = model(window.unsqueeze(0))
        total_nll += nll(
            logits[0, first_target - 1 :],
            tokens[first_target : window.numel() + 1],
        )

        # Remaining targets, each with a full block_size context.
        if tokens.numel() > block_size + 1:
            windows = tokens[1:-1].unfold(0, block_size, 1)
            targets = tokens[block_size + 1 :]

            for start in range(0, targets.numel(), batch_size):
                logits, _ = model(windows[start : start + batch_size])
                total_nll += nll(
                    logits[:, -1, :],
                    targets[start : start + batch_size],
                )
    finally:
        model.train(was_training)

    return EvaluationResult.from_nll(total_nll, target_tokens.numel())


def split_token_documents(
    tokens: Tensor,
    boundary: Tensor,
) -> list[Tensor]:
    """
    Split a token stream after each occurrence of the boundary sequence.

    The boundary stays attached to the document it ends, so concatenating the
    result gives back the original stream and no target is lost.
    """
    if tokens.ndim != 1 or boundary.ndim != 1:
        raise ValueError("tokens and boundary must be one-dimensional.")

    if boundary.numel() == 0:
        raise ValueError("boundary cannot be empty.")

    if tokens.numel() < boundary.numel():
        return [tokens]

    matches = (
        tokens.unfold(0, boundary.numel(), 1) == boundary
    ).all(dim=1)
    ends = (matches.nonzero().flatten() + boundary.numel()).tolist()

    starts = [0, *ends]
    stops = [*ends, tokens.numel()]

    return [
        tokens[start:stop]
        for start, stop in zip(starts, stops, strict=True)
        if stop > start
    ]


def evaluate_documents(
    model: nn.Module,
    documents: Iterable[Tensor],
    boundary: Tensor,
    *,
    batch_size: int = 128,
) -> EvaluationResult:
    """
    Score independent documents without carrying context between them.

    Each document starts from the boundary sequence alone, which is what
    precedes every document in the training stream.
    """
    results = [
        evaluate_stream(model, boundary, document, batch_size=batch_size)
        for document in documents
    ]

    if not results:
        raise ValueError("documents cannot be empty.")

    return EvaluationResult.from_nll(
        math.fsum(result.total_nll for result in results),
        sum(result.total_tokens for result in results),
    )
