import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from mini_transformer.config import ModelConfig
from mini_transformer.inference import TextGenerator
from mini_transformer.model import GPTLanguageModel
from mini_transformer.tokenizer import CharacterTokenizer
from service.main import create_app


class FakeGenerator:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def unsupported_characters(self, text):
        return [character for character in text if character == "€"]

    def generate(self, prompt, **options):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

        time.sleep(0.02)

        with self.lock:
            self.active -= 1

        return prompt + " continued"


class BrokenGenerator(FakeGenerator):
    def generate(self, prompt, **options):
        raise ValueError("secret internal detail")


@pytest.fixture
def client():
    with TestClient(create_app(generator=FakeGenerator())) as client:
        yield client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_generate(client):
    response = client.post(
        "/v1/generate", json={"prompt": "Hello", "max_new_tokens": 20}
    )

    assert response.status_code == 200

    result = response.json()

    assert result.pop("elapsed_ms") >= 0
    assert result == {
        "prompt": "Hello",
        "generated_text": "Hello continued",
        "max_new_tokens_requested": 20,
    }


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"prompt": ""},
        {"prompt": "x" * 4001},
        {"prompt": "x", "max_new_tokens": 0},
        {"prompt": "x", "max_new_tokens": 513},
        {"prompt": "x", "temperature": 0},
        {"prompt": "x", "temperature": 1e-300},
        {"prompt": "x", "temperature": "nan"},
        {"prompt": "x", "temperature": 2.1},
        {"prompt": "x", "top_k": 0},
        {"prompt": "x", "seed": 2**64},
        {"prompt": "x", "unexpected_field": 1},
        {"prompt": "5 €"},
    ],
)
def test_rejects_invalid_requests(client, body):
    assert client.post("/v1/generate", json=body).status_code == 422


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 401),
        ({"X-API-Key": "wrong"}, 401),
        ({"X-API-Key": "clé".encode("latin-1")}, 401),
        ({"X-API-Key": "test-secret"}, 200),
    ],
)
def test_api_key(headers, status):
    app = create_app(generator=FakeGenerator(), api_key="test-secret")

    with TestClient(app) as client:
        response = client.post(
            "/v1/generate", headers=headers, json={"prompt": "Hello"}
        )
        assert client.get("/health").status_code == 200

    assert response.status_code == status


@pytest.mark.parametrize("key", ["", "  "])
def test_blank_api_key_is_rejected_at_startup(key):
    with pytest.raises(ValueError):
        create_app(generator=FakeGenerator(), api_key=key)


def test_internal_errors_are_not_exposed():
    with TestClient(create_app(generator=BrokenGenerator())) as client:
        response = client.post("/v1/generate", json={"prompt": "Hello"})

    assert response.status_code == 500
    assert "secret" not in response.text


@pytest.mark.parametrize("limit", [1, 2])
def test_concurrent_inference_is_bounded(limit):
    generator = FakeGenerator()
    app = create_app(generator=generator, max_concurrent_requests=limit)

    with TestClient(app) as client, ThreadPoolExecutor(6) as pool:
        responses = list(
            pool.map(
                lambda _: client.post("/v1/generate", json={"prompt": "Hi"}),
                range(6),
            )
        )

    assert all(response.status_code == 200 for response in responses)
    assert generator.max_active == limit


def test_generates_with_a_real_model():
    tokenizer = CharacterTokenizer.train("the quick brown fox")
    model = GPTLanguageModel(
        ModelConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=16,
            n_layer=1,
            n_head=2,
            n_embd=16,
            dropout=0.0,
        )
    )
    app = create_app(generator=TextGenerator(model, tokenizer, "cpu"))
    body = {"prompt": "the fox", "max_new_tokens": 30, "seed": 1}

    with TestClient(app) as client:
        first = client.post("/v1/generate", json=body)
        second = client.post("/v1/generate", json=body)
        unsupported = client.post("/v1/generate", json={"prompt": "ZEBRA"})

    assert first.status_code == 200
    assert first.json()["generated_text"].startswith("the fox")
    assert first.json()["generated_text"] == second.json()["generated_text"]
    assert unsupported.status_code == 422
    assert "'Z'" in unsupported.json()["detail"]
