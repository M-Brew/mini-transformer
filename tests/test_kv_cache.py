import pytest
import torch

from mini_transformer.config import ModelConfig
from mini_transformer.generation import (
    generate_tokens,
    generate_tokens_cached,
)
from mini_transformer.model import GPTLanguageModel

VOCAB_SIZE = 32
BLOCK_SIZE = 16


@pytest.fixture
def model():
    torch.manual_seed(42)
    model = GPTLanguageModel(
        ModelConfig(
            vocab_size=VOCAB_SIZE,
            block_size=BLOCK_SIZE,
            n_layer=2,
            n_head=4,
            n_embd=32,
            dropout=0.0,
        )
    )

    # Larger weights make predictions depend clearly on every context token.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(5.0)

    return model.eval()


def random_tokens(length, batch_size=1):
    return torch.randint(0, VOCAB_SIZE, (batch_size, length))


@pytest.mark.parametrize(
    "chunks",
    [[5, 1, 2], [1] * 8, [8], [1, 15], [15, 1]],
)
def test_cached_logits_match_full_forward(model, chunks):
    tokens = random_tokens(sum(chunks), batch_size=3)

    with torch.inference_mode():
        expected, _ = model(tokens)

        cache = None
        outputs = []

        for chunk in tokens.split(chunks, dim=1):
            logits, loss, cache = model(
                chunk, past_key_values=cache, use_cache=True
            )
            assert loss is None
            outputs.append(logits)

    torch.testing.assert_close(
        torch.cat(outputs, dim=1), expected, atol=1e-4, rtol=1e-4
    )

    for key, value in cache:
        assert key.shape == value.shape == (3, 4, sum(chunks), 8)


def test_rejects_cache_overflow(model):
    _, _, cache = model(random_tokens(BLOCK_SIZE), use_cache=True)

    with pytest.raises(ValueError, match="block_size"):
        model(random_tokens(1), past_key_values=cache, use_cache=True)


def test_rejects_invalid_cache_use(model):
    tokens = random_tokens(4)
    _, _, cache = model(tokens, use_cache=True)

    with pytest.raises(ValueError, match="targets"):
        model(tokens, tokens, use_cache=True)

    with pytest.raises(ValueError, match="use_cache"):
        model(tokens, past_key_values=cache)

    with pytest.raises(ValueError, match="per block"):
        model(tokens, past_key_values=cache[:1], use_cache=True)

    with pytest.raises(ValueError, match="shape"):
        model(
            random_tokens(1, batch_size=2),
            past_key_values=cache,
            use_cache=True,
        )


# Covers staying inside the context, filling it exactly, sliding past it,
# and starting with a prompt that is already too long.
@pytest.mark.parametrize(
    ("prompt_length", "new_tokens"),
    [(5, 0), (5, 6), (5, 11), (5, 12), (14, 10), (16, 3), (20, 3)],
)
@pytest.mark.parametrize("do_sample", [False, True])
def test_cached_generation_matches_reference(
    model, prompt_length, new_tokens, do_sample
):
    prompt = random_tokens(prompt_length, batch_size=2)
    original = prompt.clone()

    outputs = [
        generate(
            model,
            prompt,
            max_new_tokens=new_tokens,
            do_sample=do_sample,
            top_k=10,
            generator=torch.Generator().manual_seed(7),
        )
        for generate in (generate_tokens, generate_tokens_cached)
    ]

    assert torch.equal(*outputs)
    assert outputs[0].size(1) == prompt_length + new_tokens
    assert torch.equal(prompt, original)


def test_cached_generation_processes_only_new_tokens(model):
    lengths = []
    model.register_forward_pre_hook(
        lambda module, args: lengths.append(args[0].size(1))
    )

    generate_tokens_cached(
        model, random_tokens(12), max_new_tokens=7, do_sample=False
    )

    # One prefill, cached steps until the context is full, then full windows.
    assert lengths == [12, 1, 1, 1, 1, 16, 16]


def test_cached_generation_stops_on_stop_token(model):
    prompt = random_tokens(4)
    first = generate_tokens_cached(
        model, prompt, max_new_tokens=1, do_sample=False
    )

    output = generate_tokens_cached(
        model,
        prompt,
        max_new_tokens=10,
        do_sample=False,
        stop_token_id=first[0, -1].item(),
    )

    assert torch.equal(output, first)


@pytest.mark.parametrize("training", [True, False])
def test_cached_generation_restores_model_mode(model, training):
    model.train(training)

    generate_tokens_cached(model, random_tokens(4), max_new_tokens=2)

    assert model.training is training
