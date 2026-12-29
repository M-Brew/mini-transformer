# Deployment

The API needs a trained checkpoint at `artifacts/checkpoints/best.pt` and the
tokenizer that `make prepare` writes to `data/processed/`.

## Docker

```bash
export API_KEY="$(openssl rand -hex 24)"
make docker-up

curl http://127.0.0.1:8080/health

curl -X POST http://127.0.0.1:8080/v1/generate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"prompt": "She could not help thinking that ", "seed": 42}'

make docker-down
```

Instead of exporting the key, you can copy `.env.example` to `.env` and set it
there. Set `HOST_PORT` to use a port other than 8080.

The image contains the code but no model. The checkpoint and tokenizer are
mounted read-only, so changing the model needs a restart, not a rebuild. The
container runs as a non-root user and uses the CPU, because Docker on macOS
cannot use the Apple GPU.

## Without Docker

`make api` starts the server with interactive documentation at
<http://127.0.0.1:8080/docs>. It reads these environment variables:

| Variable | Default |
|---|---|
| `API_KEY` | unset: no key required |
| `DEVICE` | `cpu` (faster than `mps` for this model) |
| `MODEL_CONFIG` | `configs/baseline.yaml` |
| `TOKENIZER_PATH` | `data/processed/tokenizer.json` |
| `CHECKPOINT_PATH` | `artifacts/checkpoints/best.pt` |

## API

`GET /health` returns 200 once the model has loaded.

`POST /v1/generate` accepts:

| Field | Default | Allowed |
|---|---|---|
| `prompt` | required | 1 to 4,000 characters |
| `max_new_tokens` | 100 | 1 to 512 |
| `temperature` | 0.8 | 0.01 to 2.0 |
| `top_k` | 50 | 1 to 512, or `null` |
| `do_sample` | `true` | `false` for greedy decoding |
| `seed` | random | a non-negative integer |

| Status | Meaning |
|---|---|
| 200 | `generated_text` holds the prompt and its continuation |
| 401 | Missing or wrong API key |
| 422 | Invalid field, or a character the model never saw in training |
| 500 | Generation failed; details are only in the server log |

The novels use typographic quotes, so prompts must use `’` and `“ ”`, not `'`
and `"`.

## Limits

One request is generated at a time and the rest wait, with no cap on the queue.
Requests are not batched together.

The service is suitable for local or internal use. Exposing it publicly also
needs HTTPS, rate limiting and a request size limit, usually from a reverse
proxy.

Load only checkpoints you trust. The loader uses pickle, which can execute code
embedded in a file.
