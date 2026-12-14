"""Open-loop load client: replays a Poisson trace against any /v1/completions server.

Requests are sent at their scheduled times whatever the server is doing (open loop), as token-id prompts
with greedy decoding and ignore_eos, so every server does exactly the same work. Latency is measured from
the scheduled send time to the end of the response.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass

import httpx

from llmengine.bench import summarize


@dataclass
class Item:
    at: float
    prompt: list[int]
    new_tokens: int


def make_trace(n: int, rate: float, seed: int, vocab_hi: int = 380, prompt_range=(16, 96), out_range=(8, 48)):
    rng = random.Random(seed)
    t, items = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        items.append(
            Item(
                t,
                [rng.randrange(vocab_hi) for _ in range(rng.randint(*prompt_range))],
                rng.randint(*out_range),
            )
        )
    return items


async def _one(client: httpx.AsyncClient, url: str, item: Item, start: float, stream: bool, out: list):
    await asyncio.sleep(max(0.0, start + item.at - time.perf_counter()))
    sent = start + item.at
    body = {
        "model": "m",
        "prompt": item.prompt,
        "max_tokens": item.new_tokens,
        "temperature": 0,
        "ignore_eos": True,
    }
    first = None
    if stream:
        async with client.stream("POST", url + "/v1/completions", json={**body, "stream": True}) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if first is None and line.startswith("data: {"):
                    first = time.perf_counter() - sent
    else:
        r = await client.post(url + "/v1/completions", json=body)
        r.raise_for_status()
    out.append({"latency": time.perf_counter() - sent, "ttft": first, "tokens": item.new_tokens})


async def run_trace(url: str, trace: list[Item], stream: bool = False) -> dict:
    out: list[dict] = []
    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=256)) as client:
        start = time.perf_counter()
        await asyncio.gather(*[_one(client, url, it, start, stream, out) for it in trace])
        wall = time.perf_counter() - start
    res = {
        "throughput_tok_s": sum(o["tokens"] for o in out) / wall,
        "wall_s": wall,
        "latency_s": summarize([o["latency"] for o in out]),
    }
    if stream:
        res["ttft_s"] = summarize([o["ttft"] for o in out])
    return res
