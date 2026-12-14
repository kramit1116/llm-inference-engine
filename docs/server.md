# Server

`python -m llmengine.server --model-dir DIR [--kv-blocks N --prefix-cache --max-batch 8 ...]`, or
`MODEL_DIR=... docker compose up`. `DIR` holds `config.json`, `*.safetensors`, `tokenizer.json` and
`tokenizer_config.json` (chat template and `eos_token`). The model download script is described in
`docs/models.md` (pending: the build session cannot reach Hugging Face).

| endpoint | purpose |
|---|---|
| `POST /v1/completions`, `POST /v1/chat/completions` | OpenAI-compatible, streaming (SSE) or not. Extensions: `top_k`, `ignore_eos` |
| `GET /v1/models` | the loaded model |
| `GET /healthz` | process is up |
| `GET /readyz` | engine thread alive and not failed (503 otherwise), plus queue and block counts |
| `GET /metrics` | Prometheus: requests by outcome, TTFT, inter-token latency, queue time, request time, token counts, waiting/running requests, free KV blocks, preemptions |

## How a request flows

HTTP handler (asyncio) -> `EngineWorker.submit` -> fair queue -> engine thread admits it when the engine has
room -> `ContinuousEngine.step()` produces tokens -> `on_token` callbacks -> `loop.call_soon_threadsafe` ->
the handler's asyncio queue -> incremental detokenizer and stop-string matcher -> SSE chunk. The handler never
calls the model; the engine thread never touches asyncio objects.

- **Queue limits.** The admission queue is bounded by request count and by total waiting tokens. Past either,
  the answer is `429` with `Retry-After` (one second per `max_batch` waiting requests, at least 1).
  Requests larger than the engine's `max_len` get `400`.
- **Fairness.** Tenant = hash of the bearer token (never logged in the clear), else `X-Tenant`, else
  `default`. Admission is deficit round-robin over tenants, weighted by token cost (prompt + max new tokens):
  a tenant that floods long requests cannot delay a light tenant by more than about one round. Fairness applies
  to admission only; once admitted, requests share the batch equally.
- **Validation before the engine.** Token ids must be inside the vocabulary, seeds in `[0, 2^63)`, and prompt plus
  `max_tokens` must fit both `max_len` and the KV block pool; otherwise the answer is 400. Text prompts longer than
  `max_len` x (longest token in bytes) characters are refused before tokenizing, request bodies over 2 MB get 413,
  and tokenizing runs in a worker thread (with a heap-based BPE merge, O(n log n) per word) so a long prompt cannot
  stall other requests or `/healthz`. If the engine still refuses one request, only that request fails (400).
- **Cancellation.** A client disconnect (or a stop string) cancels the job; for non-streaming requests the handler
  checks for the disconnect every 0.25 s (such a request is logged and counted as `cancelled`, answered with 499). The engine thread removes it
  at its next iteration and frees its slot or KV blocks. The queue entry of a job that never started is dropped.
- **Stop strings** are matched across token boundaries; the last `len(stop)-1` characters are held back until
  they cannot be the start of a stop string.
- **Failure.** If the engine thread raises, every in-flight and queued request gets an error, `/readyz` turns 503,
  and new requests are refused at once with 503 (`Retry-After`) rather than queued. The Docker health check uses
  `/readyz`, so a dead engine marks the container unhealthy. Restarting is the recovery; the engine thread does not
  restart itself.
- **Logs.** One JSON line per request on the `llmengine.request` logger: id, endpoint, tenant, tokens, finish
  reason, queue time, TTFT, total time.

## Tests

`tests/test_server.py` runs a real uvicorn server on a free port with the official `openai` client and
`httpx`: completions equal the engine's direct output; streaming equals non-streaming; stop strings (also when
streaming); seeds; 400s with the OpenAI error shape; JSON logs and metrics; hashed bearer tenants; a 429 with
`Retry-After` when the queue is full; a mid-stream disconnect frees all KV blocks; a two-tenant flood does not
starve the light tenant; an injected engine failure gives 500 and `/readyz` 503. `tests/test_scheduler.py`
covers the fair queue and worker without HTTP. These tests use a tiny random model and tokenizer, so they show
the plumbing is right, not that the text is good.

## Limits

One engine thread, one process: no tensor or data parallelism. `n > 1`, logprobs, tool calls and
authentication are not implemented. `Retry-After` is a simple estimate, not a measured service rate.
