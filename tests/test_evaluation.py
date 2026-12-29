import math

import pytest
import torch
from torch import nn

from mini_transformer.config import ModelConfig
from mini_transformer.evaluation import (
    evaluate_documents,
    evaluate_stream,
    evaluate_stream_reference,
    split_token_documents,
)
from mini_transformer.model import GPTLanguageModel

EVALUATORS = [evaluate_stream_reference, evaluate_stream]


class UniformModel(nn.Module):
    """Assigns equal probability to every vocabulary token."""

    def __init__(self, vocab_size: int, block_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids):
        return torch.zeros(*input_ids.shape, self.vocab_size), None


class SuccessorModel(UniformModel):
    """Predicts (last token + 1) mod V with near certainty."""

    def forward(self, input_ids):
        successor = (input_ids + 1) % self.vocab_size
        logits = nn.functional.one_hot(successor, self.vocab_size)
        return logits.float() * 100.0, None


@pytest.fixture
def gpt():
    torch.manual_seed(0)
    model = GPTLanguageModel(
        ModelConfig(
            vocab_size=11,
            block_size=6,
            n_layer=2,
            n_head=2,
            n_embd=16,
            dropout=0.5,
        )
    )

    # Larger weights make predictions depend clearly on the context.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(8.0)

    return model


@pytest.mark.parametrize("evaluate", EVALUATORS)
def test_uniform_model_perplexity_equals_vocabulary_size(evaluate):
    result = evaluate(
        UniformModel(vocab_size=8, block_size=4),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([4, 5, 6, 7, 0, 1, 2]),
    )

    assert result.total_tokens == 7
    assert result.cross_entropy == pytest.approx(math.log(8), rel=1e-5)
    assert result.perplexity == pytest.approx(8.0, rel=1e-5)


@pytest.mark.parametrize("evaluate", EVALUATORS)
@pytest.mark.parametrize("context_length", [1, 3, 4, 9])
def test_targets_are_aligned_with_predictions(evaluate, context_length):
    # Any off-by-one between logits and targets costs about 100 nats a token.
    tokens = torch.arange(context_length + 12) % 5

    result = evaluate(
        SuccessorModel(vocab_size=5, block_size=4),
        tokens[:context_length],
        tokens[context_length:],
    )

    assert result.total_tokens == 12
    assert result.perplexity == pytest.approx(1.0)


@pytest.mark.parametrize("context_length", [1, 5, 6, 7, 20])
@pytest.mark.parametrize("target_length", [1, 2, 5, 6, 7, 30])
def test_batched_evaluator_matches_reference(
    gpt, context_length, target_length
):
    context = torch.randint(0, 11, (context_length,))
    targets = torch.randint(0, 11, (target_length,))

    expected = evaluate_stream_reference(gpt, context, targets)
    actual = evaluate_stream(gpt, context, targets, batch_size=4)

    assert actual.total_tokens == expected.total_tokens == target_length
    assert actual.total_nll == pytest.approx(expected.total_nll, rel=1e-5)


@pytest.mark.parametrize("evaluate", EVALUATORS)
@pytest.mark.parametrize("training", [True, False])
def test_restores_model_mode(evaluate, training):
    model = UniformModel(vocab_size=4, block_size=3).train(training)

    evaluate(model, torch.tensor([0, 1]), torch.tensor([1, 2]))

    assert model.training is training


@pytest.mark.parametrize("evaluate", EVALUATORS)
def test_rejects_invalid_tokens(evaluate):
    model = UniformModel(vocab_size=4, block_size=3)
    valid = torch.tensor([0, 1])
    empty = torch.tensor([], dtype=torch.long)

    for context, targets in ((valid, empty), (empty, valid)):
        with pytest.raises(ValueError):
            evaluate(model, context, targets)

    with pytest.raises(ValueError):
        evaluate(model, valid, torch.tensor([4]))

    with pytest.raises(TypeError):
        evaluate(model, valid, torch.tensor([1.0]))


def test_split_token_documents_keeps_every_token():
    boundary = torch.tensor([1, 9, 1])
    tokens = torch.tensor([2, 3, 1, 9, 1, 4, 1, 9, 1, 5])

    documents = split_token_documents(tokens, boundary)

    assert [document.tolist() for document in documents] == [
        [2, 3, 1, 9, 1],
        [4, 1, 9, 1],
        [5],
    ]
    assert torch.equal(torch.cat(documents), tokens)


def test_documents_do_not_share_context(gpt):
    boundary = torch.tensor([1, 9, 1])
    first = torch.tensor([2, 3, 4, 5, 1, 9, 1])
    other = torch.tensor([7, 7, 0, 8, 1, 9, 1])
    last = torch.tensor([6, 2, 4, 1, 9, 1])

    def nll_of_last(preceding):
        both = evaluate_documents(gpt, [preceding, last], boundary)
        alone = evaluate_documents(gpt, [preceding], boundary)
        assert both.total_tokens == preceding.numel() + last.numel()
        return both.total_nll - alone.total_nll

    assert nll_of_last(first) == pytest.approx(nll_of_last(other))
