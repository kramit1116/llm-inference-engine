"""FastAPI application: /v1/completions, /v1/chat/completions (SSE streaming), /v1/models, health, metrics."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from ..chat import render_chat
from ..sampler import SamplingParams
from ..tokenizer import IncrementalDetokenizer
from .bundle import Bundle
from .metrics import Metrics
from .scheduler import EngineWorker, Job, QueueFull, WorkerDead

log = logging.getLogger("llmengine.request")


class ChatMessage(BaseModel):
    role: str
    content: str


class _Common(BaseModel):
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=1.0, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = Field(default=0, ge=0)  # extension, like vLLM
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    ignore_eos: bool = False  # extension (as in vLLM): keep generating past the end-of-sequence token
    stop: str | list[str] | None = None
    stream: bool = False
    n: int = 1


class ChatRequest(_Common):
    messages: list[ChatMessage] = Field(min_length=1)


class CompletionRequest(_Common):
    prompt: str | list[int]  # text, or token ids (as the OpenAI API allows)


def error(
    status: int, message: str, kind: str = "invalid_request_error", headers: dict[str, str] | None = None
):
    return JSONResponse(
        {"error": {"message": message, "type": kind, "code": status}}, status_code=status, headers=headers
    )


class StopMatcher:
    """Finds stop strings in a stream of text pieces, even when they span several pieces."""

    def __init__(self, stops: list[str]) -> None:
        self.stops = [s for s in stops if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buf = ""

    def feed(self, text: str) -> tuple[str, bool]:
        """Returns (text safe to send, stop found). After a stop, the text before it is returned."""
        self.buf += text
        cut = min((i for i in (self.buf.find(s) for s in self.stops) if i >= 0), default=-1)
        if cut >= 0:
            out, self.buf = self.buf[:cut], ""
            return out, True
        if self.hold == 0:
            out, self.buf = self.buf, ""
            return out, False
        safe = len(self.buf) - self.hold
        if safe <= 0:
            return "", False
        out, self.buf = self.buf[:safe], self.buf[safe:]
        return out, False

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return out


def tenant_of(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer ") and auth[7:].strip():
        return "key-" + hashlib.sha256(auth[7:].strip().encode()).hexdigest()[:8]
    return request.headers.get("x-tenant", "default")[:64]


def create_app(
    worker: EngineWorker, bundle: Bundle, default_max_tokens: int = 256, max_body_bytes: int = 2_000_000
) -> FastAPI:
    metrics = Metrics()
    tok = bundle.tokenizer

    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if worker.thread is None:
            worker.start()
        yield
        worker.stop()

    app = FastAPI(title="llmengine", lifespan=lifespan)  # type: ignore[arg-type]

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Response:
        alive = worker.thread is not None and worker.thread.is_alive() and worker.error is None
        body = {"ready": alive, **worker.stats()}
        return JSONResponse(body, status_code=200 if alive else 503)

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(metrics.render(worker.stats()), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": bundle.name, "object": "model", "owned_by": "llmengine"}]}

    async def handle(request: Request, kind: str) -> Response:
        endpoint = "chat" if kind == "chat" else "completions"
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > max_body_bytes:
            metrics.requests.labels(endpoint, "invalid").inc()
            return error(413, f"request body is larger than {max_body_bytes} bytes")
        try:
            raw = await request.json()
            body = (ChatRequest if kind == "chat" else CompletionRequest).model_validate(raw)
        except (ValidationError, ValueError) as exc:
            metrics.requests.labels(endpoint, "invalid").inc()
            return error(400, str(exc)[:500])
        if body.n != 1:
            metrics.requests.labels(endpoint, "invalid").inc()
            return error(400, "only n=1 is supported")
        text: str | list[int]
        if kind == "chat":
            assert isinstance(body, ChatRequest)
            try:
                text = render_chat(
                    bundle.chat_template, [m.model_dump() for m in body.messages],
                    True, bundle.bos_token, bundle.eos_token,
                )  # fmt: skip
            except Exception as exc:
                metrics.requests.labels(endpoint, "invalid").inc()
                return error(400, f"chat template failed: {exc}")
        else:
            assert isinstance(body, CompletionRequest)
            text = body.prompt
        if isinstance(text, str):
            # No prompt of this many characters can fit: refuse before spending any time tokenizing it.
            limit_chars = worker.engine.max_len * tok.max_token_bytes
            if len(text) > limit_chars:
                metrics.requests.labels(endpoint, "invalid").inc()
                max_len = worker.engine.max_len
                msg = f"prompt is {len(text)} characters; at most {limit_chars} can fit in {max_len} tokens"
                return error(400, msg)
            # Pure-Python tokenizing must not block the event loop (streams in flight, health checks).
            prompt_ids = await asyncio.to_thread(tok.encode, text)
        else:
            prompt_ids = text
        vocab = bundle.model.cfg.vocab_size
        if prompt_ids and not all(0 <= t < vocab for t in prompt_ids):
            metrics.requests.labels(endpoint, "invalid").inc()
            return error(400, f"token ids must be in [0, {vocab})")
        if not prompt_ids:
            metrics.requests.labels(endpoint, "invalid").inc()
            return error(400, "empty prompt")
        stops = [body.stop] if isinstance(body.stop, str) else list(body.stop or [])
        params = SamplingParams(body.temperature, body.top_k, body.top_p, body.seed)

        loop = asyncio.get_running_loop()
        events: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def on_event(kind_: str, value: object) -> None:
            loop.call_soon_threadsafe(events.put_nowait, (kind_, value))

        job = Job(
            id=f"{'chatcmpl' if kind == 'chat' else 'cmpl'}-{uuid.uuid4().hex[:16]}",
            tenant=tenant_of(request),
            prompt=prompt_ids,
            max_new_tokens=body.max_tokens or default_max_tokens,
            params=params,
            stop_ids=frozenset() if body.ignore_eos else bundle.eos_ids,
            on_event=on_event,
        )
        try:
            worker.submit(job)
        except QueueFull as exc:
            metrics.requests.labels(endpoint, "rejected").inc()
            return error(429, exc.reason, "rate_limit_error", {"Retry-After": str(exc.retry_after)})
        except ValueError as exc:
            metrics.requests.labels(endpoint, "invalid").inc()
            return error(400, str(exc))
        except WorkerDead as exc:
            metrics.requests.labels(endpoint, "unavailable").inc()
            return error(503, str(exc)[:200], "server_error", {"Retry-After": "30"})

        created = int(time.time())
        detok = IncrementalDetokenizer(tok)
        matcher = StopMatcher(stops)
        state: dict[str, Any] = {"tokens": 0, "finish": None, "finished": False}

        last_poll = [time.monotonic()]

        async def next_event(watch_client: bool) -> tuple[str, Any] | None:
            """The next engine event, or None if the client hung up.

            A non-streaming request has nothing else that notices a client that gave up, so check for the
            disconnect every 0.25 s, whether or not events keep arriving (streaming responses are cancelled by
            the server itself)."""
            if not watch_client:
                return await events.get()
            while True:
                if time.monotonic() - last_poll[0] >= 0.25:
                    last_poll[0] = time.monotonic()
                    if await request.is_disconnected():
                        return None
                try:
                    return await asyncio.wait_for(events.get(), timeout=0.25)
                except TimeoutError:
                    continue

        async def pieces(watch_client: bool = False) -> AsyncIterator[tuple[str, str | None]]:
            """Yields (text, finish_reason); finish_reason is set on the last item."""
            try:
                while True:
                    got = await next_event(watch_client)
                    if got is None:  # the client is gone: the finally below cancels the job
                        return
                    ev, val = got
                    if ev == "token":
                        if val in bundle.eos_ids and not body.ignore_eos:
                            continue
                        state["tokens"] += 1
                        out, hit = matcher.feed(detok.push(val))
                        if hit:
                            worker.cancel(job.id)
                            state["finish"] = "stop"
                            yield out, "stop"
                            return
                        if out:
                            yield out, None
                    elif ev == "done":
                        tail = matcher.feed(detok.flush())[0] + matcher.flush()
                        reason = "stop" if val == "stop" else "length"
                        state["finish"] = reason
                        yield tail, reason
                        return
                    elif ev == "rejected":  # the engine refused this one request; it keeps serving others
                        state["finish"], state["message"] = "rejected", str(val)
                        yield "", "rejected"
                        return
                    else:
                        state["finish"] = "error"
                        yield "", "error"
                        return
            finally:
                state["finished"] = state["finish"] is not None
                if not state["finished"]:
                    worker.cancel(job.id)  # client went away: free the engine slot and KV blocks
                    state["finish"] = "cancelled"
                _record(job, state, endpoint)

        def _record(job: Job, st: dict[str, Any], endpoint: str) -> None:
            now = time.perf_counter()
            req = job.request
            outcome = "ok" if st["finish"] in ("stop", "length") else str(st["finish"])
            metrics.requests.labels(endpoint, outcome).inc()
            metrics.prompt_tokens.inc(len(job.prompt))
            metrics.completion_tokens.inc(st["tokens"])
            metrics.e2e.observe(now - job.submitted_at)
            ttft = queue_s = None
            if req is not None and req.first_token_at is not None:
                ttft = req.first_token_at - job.submitted_at
                metrics.ttft.observe(ttft)
                ts = req.token_times
                for a, b in zip(ts, ts[1:], strict=False):
                    metrics.itl.observe(b - a)
            if job.engine_admitted_at is not None:
                queue_s = job.engine_admitted_at - job.submitted_at
                metrics.queue_time.observe(queue_s)
            log.info(
                json.dumps(
                    {
                        "event": "request",
                        "id": job.id,
                        "endpoint": endpoint,
                        "tenant": job.tenant,
                        "prompt_tokens": len(job.prompt),
                        "completion_tokens": st["tokens"],
                        "finish_reason": st["finish"],
                        "ttft_s": ttft,
                        "queue_s": queue_s,
                        "total_s": round(now - job.submitted_at, 4),
                    }
                )  # fmt: skip
            )

        def chunk(text: str, finish: str | None, first: bool = False) -> dict[str, Any]:
            if kind == "chat":
                delta: dict[str, Any] = {}
                if first:
                    delta["role"] = "assistant"
                if text:
                    delta["content"] = text
                choice = {"index": 0, "delta": delta, "finish_reason": finish}
                obj = "chat.completion.chunk"
            else:
                choice = {"index": 0, "text": text, "finish_reason": finish}
                obj = "text_completion"
            return {
                "id": job.id,
                "object": obj,
                "created": created,
                "model": bundle.name,
                "choices": [choice],
            }

        if body.stream:

            async def sse() -> AsyncIterator[str]:
                if kind == "chat":
                    yield f"data: {json.dumps(chunk('', None, first=True))}\n\n"
                async for text, finish in pieces():
                    if finish in ("error", "rejected"):
                        message = state.get("message", "engine failure")
                        yield f"data: {json.dumps({'error': {'message': message}})}\n\n"
                        break
                    if text or finish:
                        yield f"data: {json.dumps(chunk(text, finish))}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                sse(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Request-Id": job.id},
            )

        parts: list[str] = []
        reason = "length"
        async for text, finish in pieces(watch_client=True):
            parts.append(text)
            if finish == "rejected":
                return error(400, state["message"])
            if finish == "error":
                return error(500, "engine failure", "server_error")
            if finish:
                reason = finish
        if state["finish"] == "cancelled":  # the client hung up before the answer was ready
            return Response(status_code=499)
        out_text = "".join(parts)
        usage = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": state["tokens"],
            "total_tokens": len(prompt_ids) + state["tokens"],
        }
        if kind == "chat":
            choice = {
                "index": 0,
                "message": {"role": "assistant", "content": out_text},
                "finish_reason": reason,
            }
            obj = "chat.completion"
        else:
            choice = {"index": 0, "text": out_text, "finish_reason": reason}
            obj = "text_completion"
        return JSONResponse(
            {
                "id": job.id,
                "object": obj,
                "created": created,
                "model": bundle.name,
                "choices": [choice],
                "usage": usage,
            },
            headers={"X-Request-Id": job.id},
        )

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        return await handle(request, "chat")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await handle(request, "completion")

    return app
