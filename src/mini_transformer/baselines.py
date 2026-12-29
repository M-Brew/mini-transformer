from __future__ import annotations

import torch
from torch import Tensor

from mini_transformer.evaluation import EvaluationResult


class BigramBaseline:
    """
    Character-level bigram model with Laplace smoothing.

    P(j | i) = (count(i, j) + a) / (count(i, *) + a * V)
    """

    def __init__(self, vocab_size: int, smoothing: float = 1.0) -> None:
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if smoothing <= 0:
            raise ValueError("smoothing must be positive.")

        self.vocab_size = vocab_size
        self.smoothing = smoothing
        self.probabilities: Tensor | None = None

    def _validate_tokens(self, tokens: Tensor) -> None:
        if tokens.ndim != 1:
            raise ValueError("tokens must be one-dimensional.")

        if tokens.dtype != torch.long:
            raise TypeError("tokens must have dtype torch.long.")

        if tokens.numel() == 0:
            raise ValueError("tokens cannot be empty.")

        if tokens.min() < 0 or tokens.max() >= self.vocab_size:
            raise ValueError("Token ID outside vocabulary.")

    def fit(self, tokens: Tensor) -> None:
        """Estimate transition probabilities. Pass training tokens only."""
        self._validate_tokens(tokens)

        if tokens.numel() < 2:
            raise ValueError("At least two tokens are required.")

        counts = torch.bincount(
            tokens[:-1] * self.vocab_size + tokens[1:],
            minlength=self.vocab_size**2,
        ).reshape(self.vocab_size, self.vocab_size)

        smoothed = counts.to(torch.float64) + self.smoothing

        self.probabilities = smoothed / smoothed.sum(dim=1, keepdim=True)

    def evaluate(
        self,
        context_tokens: Tensor,
        target_tokens: Tensor,
    ) -> EvaluationResult:
        """
        Score every target once, as a continuation of context_tokens.

        Only the final context token matters. Because every document in the
        corpus ends with the same boundary, the result is the same whether
        documents are scored separately or as one stream.
        """
        if self.probabilities is None:
            raise RuntimeError("Call fit() before evaluate().")

        self._validate_tokens(context_tokens)
        self._validate_tokens(target_tokens)

        previous = torch.cat([context_tokens[-1:], target_tokens[:-1]])
        probabilities = self.probabilities[previous, target_tokens]

        return EvaluationResult.from_nll(
            -torch.log(probabilities).sum().item(),
            target_tokens.numel(),
        )
