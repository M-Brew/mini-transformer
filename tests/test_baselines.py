import math

import pytest
import torch

from mini_transformer.baselines import BigramBaseline


def test_probabilities_sum_to_one():
    baseline = BigramBaseline(vocab_size=3)
    baseline.fit(torch.tensor([0, 1, 0, 1, 2, 1, 0]))

    assert torch.allclose(
        baseline.probabilities.sum(dim=1),
        torch.ones(3, dtype=torch.float64),
    )


def test_smoothed_probabilities_match_hand_calculation():
    baseline = BigramBaseline(vocab_size=2, smoothing=1.0)

    # Transitions: 0->1 twice, 1->0 once.
    baseline.fit(torch.tensor([0, 1, 0, 1]))

    expected = torch.tensor(
        [[1 / 4, 3 / 4], [2 / 3, 1 / 3]],
        dtype=torch.float64,
    )
    assert torch.allclose(baseline.probabilities, expected)

    result = baseline.evaluate(torch.tensor([0]), torch.tensor([1, 0]))

    assert result.total_tokens == 2
    assert result.total_nll == pytest.approx(
        -math.log(3 / 4) - math.log(2 / 3)
    )


def test_evaluation_does_not_change_the_fitted_model():
    baseline = BigramBaseline(vocab_size=3)
    baseline.fit(torch.tensor([0, 1, 2, 0]))
    before = baseline.probabilities.clone()

    baseline.evaluate(torch.tensor([0]), torch.tensor([2, 1, 0]))

    assert torch.equal(baseline.probabilities, before)


def test_evaluation_requires_fitted_model():
    with pytest.raises(RuntimeError):
        BigramBaseline(vocab_size=3).evaluate(
            torch.tensor([0, 1]),
            torch.tensor([1]),
        )


def test_rejects_invalid_tokens():
    baseline = BigramBaseline(vocab_size=3)

    for tokens in ([0, 1, 3], [0, -1], [0]):
        with pytest.raises(ValueError):
            baseline.fit(torch.tensor(tokens))
