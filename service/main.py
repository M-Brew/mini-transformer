from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Annotated

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from mini_transformer.inference import TextGenerator, load_trained_generator

logger = logging.getLogger("uvicorn.error")


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=100, ge=1, le=512)
    # Values near zero overflow the logits; use do_sample=false for greedy.
    temperature: float = Field(default=0.8, ge=0.01, le=2.0)
    top_k: int | None = Field(default=50, ge=1, le=512)
    do_sample: bool = True
    # The range torch accepts as a seed.
    seed: int | None = Field(default=None, ge=0, lt=2**63)


class GenerateResponse(BaseModel):
    prompt: str
    generated_text: str
    max_new_tokens_requested: int
    elapsed_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


def load_generator_from_environment() -> TextGenerator:
    return load_trained_generator(
        config_path=os.getenv("MODEL_CONFIG", "configs/baseline.yaml"),
        tokenizer_path=os.getenv(
            "TOKENIZER_PATH", "data/processed/tokenizer.json"
        ),
        checkpoint_path=os.getenv(
            "CHECKPOINT_PATH", "artifacts/checkpoints/best.pt"
        ),
        device=torch.device(os.getenv("DEVICE", "cpu")),
    )


def create_app(
    generator: TextGenerator | None = None,
    api_key: str | None = None,
    max_concurrent_requests: int = 1,
) -> FastAPI:
    """
    Build the API. Without a generator, one is loaded from the environment
    at startup, and startup fails if it cannot be loaded.
    """
    if max_concurrent_requests <= 0:
        raise ValueError("max_concurrent_requests must be positive.")

    if api_key is not None and not api_key.strip():
        raise ValueError("API_KEY is set but blank. Set a key or unset it.")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if api_key is None:
            logger.warning("API_KEY is not set: requests need no key.")

        app.state.generator = generator or load_generator_from_environment()
        app.state.inference_slots = asyncio.Semaphore(max_concurrent_requests)
        logger.info("Language model ready.")

        yield

    app = FastAPI(
        title="Mini Transformer Inference API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> HealthResponse:
        # The server accepts requests only after the model has loaded.
        return HealthResponse(status="ok", model_loaded=True)

    @app.post("/v1/generate")
    async def generate(
        payload: GenerateRequest,
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> GenerateResponse:
        if api_key is not None and not hmac.compare_digest(
            (x_api_key or "").encode(), api_key.encode()
        ):
            raise HTTPException(401, "Invalid or missing API key.")

        model_generator = app.state.generator
        unsupported = model_generator.unsupported_characters(payload.prompt)

        if unsupported:
            raise HTTPException(
                422,
                "The prompt contains characters the model was not trained "
                f"on: {' '.join(map(repr, unsupported[:10]))}",
            )

        # Each request holds its own KV cache, so running requests are
        # limited; the rest wait here.
        async with app.state.inference_slots:
            started = time.perf_counter()

            try:
                generated_text = await run_in_threadpool(
                    model_generator.generate,
                    payload.prompt,
                    max_new_tokens=payload.max_new_tokens,
                    temperature=payload.temperature,
                    top_k=payload.top_k,
                    do_sample=payload.do_sample,
                    seed=payload.seed,
                )
            except Exception as error:
                # Details go to the log, never to the client.
                logger.exception("Generation failed.")
                raise HTTPException(
                    500, "Text generation failed."
                ) from error

            elapsed_ms = (time.perf_counter() - started) * 1000

        return GenerateResponse(
            prompt=payload.prompt,
            generated_text=generated_text,
            max_new_tokens_requested=payload.max_new_tokens,
            elapsed_ms=round(elapsed_ms, 2),
        )

    return app


app = create_app(api_key=os.getenv("API_KEY"))
