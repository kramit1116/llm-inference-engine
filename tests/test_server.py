import json
import logging
import threading
import time

import httpx
import pytest
from openai import OpenAI

from llmengine.generate import generate_cached
from llmengine.server.scheduler import Limits
from serverfix import make_bundle_dir, serve


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory):
    return make_bundle_dir(tmp_path_factory.mktemp("bundle"))


@pytest.fixture(scope="module")
def srv(bundle_dir):
    with serve(bundle_dir) as s:
        yield s


def client(url):
    return OpenAI(base_url=url + "/v1", api_key="test", max_retries=0)


def test_health_ready_models_metrics(srv):
    url, _, _ = srv
    assert httpx.get(url + "/healthz").json() == {"status": "ok"}
    ready = httpx.get(url + "/readyz")
    assert ready.status_code == 200 and ready.json()["ready"] is True
    assert client(url).models.list().data[0].id == "tiny"
    assert "llm_requests_total" in httpx.get(url + "/metrics").text


def test_completion_matches_engine_directly(srv):
    url, _, bundle = srv
    r = client(url).completions.create(model="tiny", prompt="Hello, world", max_tokens=12, temperature=0)
    want = bundle.tokenizer.decode(
        generate_cached(bundle.model, bundle.tokenizer.encode("Hello, world"), 12).token_ids
    )
    assert r.choices[0].text == want
    assert r.choices[0].finish_reason == "length"
    assert r.usage.completion_tokens == 12 and r.usage.prompt_tokens == len(
        bundle.tokenizer.encode("Hello, world")
    )


def test_chat_and_streaming_agree(srv):
    url, _, _ = srv
    c = client(url)
    msgs = [{"role": "user", "content": "The quick brown"}]
    whole = c.chat.completions.create(model="tiny", messages=msgs, max_tokens=20, temperature=0)
    stream = c.chat.completions.create(model="tiny", messages=msgs, max_tokens=20, temperature=0, stream=True)
    chunks = list(stream)
    assert chunks[0].choices[0].delta.role == "assistant"
    text = "".join(ch.choices[0].delta.content or "" for ch in chunks)
    assert text == whole.choices[0].message.content
    assert chunks[-1].choices[0].finish_reason == "length"
    assert len(chunks) > 3  # really streamed in pieces


def test_seed_makes_sampling_reproducible(srv):
    url, _, _ = srv
    kw = dict(model="tiny", prompt="Hello", max_tokens=10, temperature=1.2, seed=5)
    a = client(url).completions.create(**kw).choices[0].text
    assert a == client(url).completions.create(**kw).choices[0].text


def test_stop_string_across_tokens(srv):
    url, _, _ = srv
    c = client(url)
    full = c.completions.create(model="tiny", prompt="Hello", max_tokens=24, temperature=0).choices[0].text
    assert len(full) > 12
    stop = full[6:10]
    got = c.completions.create(model="tiny", prompt="Hello", max_tokens=24, temperature=0, stop=stop)
    assert got.choices[0].finish_reason == "stop"
    assert got.choices[0].text == full[: full.find(stop)]
    streamed = "".join(
        ch.choices[0].text
        for ch in c.completions.create(
            model="tiny", prompt="Hello", max_tokens=24, temperature=0, stop=stop, stream=True
        )
    )
    assert streamed == full[: full.find(stop)]


@pytest.mark.parametrize(
    "path,body",
    [
        ("/v1/chat/completions", {"messages": []}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "n": 2}),
        ("/v1/completions", {"prompt": "x", "temperature": -1}),
        ("/v1/completions", {"prompt": "x", "max_tokens": 0}),
        ("/v1/completions", {"prompt": ""}),
        ("/v1/completions", {"prompt": "x " * 200}),
        ("/v1/completions", {}),
    ],
)
def test_bad_requests_are_400_with_openai_error_shape(srv, path, body):
    r = httpx.post(srv[0] + path, json=body)
    assert r.status_code == 400
    assert {"message", "type", "code"} <= set(r.json()["error"])


def test_invalid_json_body(srv):
    r = httpx.post(
        srv[0] + "/v1/completions", content=b"{not json", headers={"content-type": "application/json"}
    )
    assert r.status_code == 400


def test_request_log_is_json_and_metrics_move(srv, caplog):
    url, _, _ = srv
    caplog.set_level(logging.INFO, logger="llmengine.request")
    httpx.post(
        url + "/v1/completions",
        json={"prompt": "Hello", "max_tokens": 4, "temperature": 0},
        headers={"X-Tenant": "acme"},
    )
    recs = [json.loads(r.message) for r in caplog.records if r.name == "llmengine.request"]
    rec = recs[-1]
    assert rec["tenant"] == "acme" and rec["completion_tokens"] == 4 and rec["finish_reason"] == "length"
    assert rec["ttft_s"] > 0 and rec["total_s"] >= rec["ttft_s"]
    m = httpx.get(url + "/metrics").text
    assert 'llm_requests_total{endpoint="completions",outcome="ok"}' in m
    assert "llm_ttft_seconds_count" in m and "llm_free_kv_blocks" in m


def test_bearer_keys_become_hashed_tenants(srv, caplog):
    caplog.set_level(logging.INFO, logger="llmengine.request")
    httpx.post(
        srv[0] + "/v1/completions",
        json={"prompt": "Hi", "max_tokens": 1},
        headers={"Authorization": "Bearer sk-secret"},
    )
    rec = json.loads([r.message for r in caplog.records if r.name == "llmengine.request"][-1])
    assert rec["tenant"].startswith("key-") and "secret" not in json.dumps(rec)


def test_429_with_retry_after_when_queue_is_full(bundle_dir):
    with serve(bundle_dir, max_batch=1, limits=Limits(max_waiting=1), step_delay=0.03) as (url, _, _):
        body = {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "ignore_eos": True,
            "stream": True,
            "temperature": 0,
        }
        with httpx.Client(timeout=30) as c:
            with c.stream("POST", url + "/v1/chat/completions", json=body) as r1:
                assert r1.status_code == 200
                lines = r1.iter_lines()  # keep a reference: a dropped iterator closes the connection
                next(lines)  # request 1 is running
                with c.stream("POST", url + "/v1/chat/completions", json=body) as r2:
                    assert r2.status_code == 200  # waits in the admission queue
                    time.sleep(0.2)
                    r3 = c.post(url + "/v1/chat/completions", json={**body, "stream": False})
                    assert r3.status_code == 429
                    assert int(r3.headers["retry-after"]) >= 1
                    assert r3.json()["error"]["type"] == "rate_limit_error"
        assert 'outcome="rejected"' in httpx.get(url + "/metrics").text


def test_client_disconnect_frees_blocks_and_slot(bundle_dir):
    with serve(bundle_dir, max_batch=2, paged_blocks=40, step_delay=0.02) as (url, worker, _):
        body = {"prompt": "Hello", "max_tokens": 100, "stream": True, "temperature": 0, "ignore_eos": True}
        with httpx.Client(timeout=30) as c, c.stream("POST", url + "/v1/completions", json=body) as r:
            lines = r.iter_lines()
            for _ in range(3):
                next(lines)
            assert worker.engine.backend.blocks.num_free < 40  # blocks are in use mid-stream
        # the context manager closed the connection: the server must notice and clean up
        deadline = time.time() + 10
        while time.time() < deadline and (
            worker.stats()["running"] or worker.engine.backend.blocks.num_free != 40
        ):
            time.sleep(0.05)
        assert worker.stats()["running"] == 0 and worker.engine.backend.blocks.num_free == 40
        assert 'outcome="cancelled"' in httpx.get(url + "/metrics").text


def test_two_tenant_flood_light_tenant_is_not_starved(bundle_dir):
    with serve(bundle_dir, max_batch=1, limits=Limits(max_waiting=64, quantum=64), step_delay=0.02) as (
        url,
        _,
        _,
    ):
        done: list[str] = []
        lock = threading.Lock()

        def call(tenant, i, tokens):
            r = httpx.post(
                url + "/v1/completions",
                json={
                    "prompt": "Hello world " * 3,
                    "max_tokens": tokens,
                    "temperature": 0,
                    "ignore_eos": True,
                },
                headers={"X-Tenant": tenant},
                timeout=120,
            )
            assert r.status_code == 200
            with lock:
                done.append(f"{tenant}{i}")

        flood = [threading.Thread(target=call, args=("flood", i, 24)) for i in range(8)]
        for t in flood:
            t.start()
            time.sleep(0.02)
        time.sleep(0.3)
        light = threading.Thread(target=call, args=("light", 0, 4))
        light.start()
        for t in [*flood, light]:
            t.join(120)
        assert len(done) == 9
        assert done.index("light0") <= 4, done  # served long before the flood finishes


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_engine_failure_is_reported_not_hung(bundle_dir):
    with serve(bundle_dir) as (url, worker, _):
        original = worker.engine.step

        def boom():
            raise RuntimeError("injected")

        worker.engine.step = boom  # type: ignore[method-assign]
        r = httpx.post(url + "/v1/completions", json={"prompt": "Hello", "max_tokens": 4}, timeout=20)
        assert r.status_code == 500
        assert httpx.get(url + "/readyz").status_code == 503
        worker.engine.step = original  # type: ignore[method-assign]


def test_prompt_may_be_a_list_of_token_ids(srv):
    url, _, bundle = srv
    ids = bundle.tokenizer.encode("Hello, world")
    a = httpx.post(url + "/v1/completions", json={"prompt": ids, "max_tokens": 6, "temperature": 0}).json()
    b = httpx.post(
        url + "/v1/completions", json={"prompt": "Hello, world", "max_tokens": 6, "temperature": 0}
    ).json()
    assert a["choices"][0]["text"] == b["choices"][0]["text"] and a["usage"] == b["usage"]
