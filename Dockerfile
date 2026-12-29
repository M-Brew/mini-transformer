FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN useradd --create-home app

# CPU-only PyTorch: containers cannot use the Apple GPU, and the default Linux
# build can pull in several gigabytes of CUDA libraries. Installed first so
# that code changes do not repeat the download.
RUN pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[service]"

COPY service ./service
COPY configs ./configs

USER app

EXPOSE 8000

# The checkpoint and tokenizer are not in the image; mount them at runtime.
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000"]
