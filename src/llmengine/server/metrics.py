"""Prometheus metrics, one registry per app so tests can create many apps."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "llm_requests_total", "Requests by outcome", ["endpoint", "outcome"], registry=r
        )
        self.ttft = Histogram(
            "llm_ttft_seconds", "Submission to first token", buckets=LATENCY_BUCKETS, registry=r
        )
        self.itl = Histogram(
            "llm_inter_token_seconds", "Gap between tokens", buckets=LATENCY_BUCKETS, registry=r
        )
        self.queue_time = Histogram(
            "llm_queue_seconds", "Submission to engine admission", buckets=LATENCY_BUCKETS, registry=r
        )
        self.e2e = Histogram("llm_request_seconds", "Whole request", buckets=LATENCY_BUCKETS, registry=r)
        self.prompt_tokens = Counter("llm_prompt_tokens_total", "Prompt tokens", registry=r)
        self.completion_tokens = Counter("llm_completion_tokens_total", "Generated tokens", registry=r)
        self.waiting = Gauge("llm_waiting_requests", "Requests in the admission queue", registry=r)
        self.running = Gauge("llm_running_requests", "Requests inside the engine", registry=r)
        self.free_blocks = Gauge("llm_free_kv_blocks", "Free KV blocks (-1 without paging)", registry=r)
        self.preemptions = Gauge("llm_preemptions", "Preemptions so far", registry=r)

    def render(self, stats: dict[str, int]) -> bytes:
        self.waiting.set(stats["waiting"])
        self.running.set(stats["running"])
        self.free_blocks.set(stats["free_blocks"])
        self.preemptions.set(stats["preemptions"])
        return generate_latest(self.registry)
