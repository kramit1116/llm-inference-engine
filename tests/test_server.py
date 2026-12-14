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


# --- review round 1, finding 1: one bad request must never take the service down ---


def _still_serves(url: str) -> None:
    r = httpx.post(
        url + "/v1/completions", json={"prompt": "Hello", "max_tokens": 3, "temperature": 0}, timeout=20
    )
    assert r.status_code == 200 and r.json()["usage"]["completion_tokens"] == 3
    assert httpx.get(url + "/readyz").status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": [10**8], "max_tokens": 4},  # id outside the vocabulary
        {"prompt": [-1, 5], "max_tokens": 4},  # negative id
        {"prompt": "Hi", "max_tokens": 2, "seed": 2**64, "temperature": 1},  # seed outside 64 bits
        {"prompt": "Hi", "max_tokens": 2, "seed": -1, "temperature": 1},
    ],
)
def test_malformed_requests_get_400_and_the_service_keeps_serving(bundle_dir, body):
    with serve(bundle_dir, paged_blocks=40) as (url, worker, _):
        r = httpx.post(url + "/v1/completions", json=body, timeout=20)
        assert r.status_code == 400 and "message" in r.json()["error"]
        _still_serves(url)
        assert worker.error is None


def test_request_larger_than_the_kv_pool_is_a_400_not_a_dead_engine(bundle_dir):
    with serve(bundle_dir, paged_blocks=4) as (url, worker, _):  # 4 blocks = 64 tokens, max_len is 128
        r = httpx.post(url + "/v1/completions", json={"prompt": "Hello", "max_tokens": 100}, timeout=20)
        assert r.status_code == 400 and "KV block pool" in r.json()["error"]["message"]
        _still_serves(url)


def test_engine_refusing_one_request_fails_only_that_request(bundle_dir):
    with serve(bundle_dir) as (url, worker, _):
        real_add = worker.engine.add

        def picky(req):
            if req.max_new_tokens == 7:
                raise RuntimeError("refused on purpose")
            real_add(req)

        worker.engine.add = picky  # type: ignore[method-assign]
        r = httpx.post(url + "/v1/completions", json={"prompt": "Hello", "max_tokens": 7}, timeout=20)
        assert r.status_code == 400 and "refused on purpose" in r.json()["error"]["message"]
        worker.engine.add = real_add  # type: ignore[method-assign]
        _still_serves(url)
        assert worker.error is None and not worker.active


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_after_a_fatal_engine_error_new_requests_fail_fast_and_queued_ones_are_released(bundle_dir):
    with serve(bundle_dir, max_batch=1, step_delay=0.05) as (url, worker, _):
        real_step = worker.engine.step
        calls = {"n": 0}

        def boom():
            calls["n"] += 1
            if calls["n"] >= 3:
                raise RuntimeError("injected")
            real_step()

        worker.engine.step = boom  # type: ignore[method-assign]
        results: list[httpx.Response] = []

        def call():
            results.append(
                httpx.post(
                    url + "/v1/completions",
                    json={"prompt": "Hello", "max_tokens": 50, "ignore_eos": True},
                    timeout=30,
                )
            )

        threads = [threading.Thread(target=call) for _ in range(3)]  # one runs, two wait in the fair queue
        for t in threads:
            t.start()
            time.sleep(0.05)
        for t in threads:
            t.join(30)
        assert len(results) == 3 and all(r.status_code == 500 for r in results)  # nobody hangs
        t0 = time.time()
        late = httpx.post(url + "/v1/completions", json={"prompt": "Hello", "max_tokens": 3}, timeout=10)
        assert late.status_code == 503 and time.time() - t0 < 2  # fail fast, with a status that says why
        assert httpx.get(url + "/readyz").status_code == 503
        worker.engine.step = real_step  # type: ignore[method-assign]


# --- review round 1, finding 2: a huge prompt must not stall the server ---


def test_huge_prompt_is_rejected_quickly_and_health_stays_fast(srv):
    url, _, _ = srv
    big = "he" * 50_000
    answers: dict[str, float] = {}

    def post():
        t0 = time.time()
        r = httpx.post(url + "/v1/completions", json={"prompt": big, "max_tokens": 1}, timeout=60)
        answers["status"], answers["took"] = r.status_code, time.time() - t0

    t = threading.Thread(target=post)
    t.start()
    time.sleep(0.05)
    t0 = time.time()
    assert httpx.get(url + "/healthz", timeout=10).status_code == 200
    health_took = time.time() - t0
    t.join(60)
    assert answers["status"] == 400 and answers["took"] < 2.0 and health_took < 1.0


def test_long_word_inside_the_limit_is_tokenized_off_the_event_loop(bundle_dir):
    with serve(bundle_dir) as (url, _, bundle):
        limit = 128 * bundle.tokenizer.max_token_bytes
        word = "he" * min(limit // 2, 600)  # long, but fewer than max_len tokens after merging
        t0 = time.time()
        r = httpx.post(url + "/v1/completions", json={"prompt": word, "max_tokens": 1}, timeout=30)
        assert r.status_code in (200, 400)  # 400 only if it needs more than max_len tokens
        assert time.time() - t0 < 5
        assert httpx.get(url + "/healthz").status_code == 200


def test_body_size_limit(bundle_dir):
    with serve(bundle_dir) as (url, _, _):
        body = b'{"prompt": "' + b"x" * 2_500_000 + b'"}'
        r = httpx.post(
            url + "/v1/completions", content=body, headers={"content-type": "application/json"}, timeout=30
        )
        assert r.status_code == 413
        assert httpx.get(url + "/healthz").status_code == 200


# --- review round 1, finding 3: a non-streaming client that hangs up must be cancelled ---


def test_non_streaming_disconnect_cancels_the_job_and_frees_blocks(bundle_dir, caplog):
    caplog.set_level(logging.INFO, logger="llmengine.request")
    with serve(bundle_dir, max_batch=2, paged_blocks=40, step_delay=0.03) as (url, worker, _):
        body = {"prompt": "Hello", "max_tokens": 100, "temperature": 0, "ignore_eos": True}
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(url + "/v1/completions", json=body, timeout=0.4)  # the client gives up after 0.4 s
        deadline = time.time() + 10
        while time.time() < deadline and (
            worker.stats()["running"] or worker.engine.backend.blocks.num_free != 40
        ):
            time.sleep(0.05)
        assert worker.stats()["running"] == 0 and worker.engine.backend.blocks.num_free == 40
        for _ in range(100):  # the request is recorded right after the job is cancelled
            if 'outcome="cancelled"' in httpx.get(url + "/metrics").text:
                break
            time.sleep(0.05)
        assert 'outcome="cancelled"' in httpx.get(url + "/metrics").text
        rec = json.loads([r.message for r in caplog.records if r.name == "llmengine.request"][-1])
        assert rec["finish_reason"] == "cancelled" and rec["completion_tokens"] < 100
        assert (
            httpx.post(
                url + "/v1/completions", json={"prompt": "Hi", "max_tokens": 2}, timeout=20
            ).status_code
            == 200
        )
