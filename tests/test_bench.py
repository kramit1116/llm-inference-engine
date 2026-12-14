import json

import pytest

from llmengine.bench import BenchResult, percentile, summarize, time_repeated


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4
    assert percentile([7], 95) == 7


def test_percentile_empty_raises():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summarize_keys():
    s = summarize([1.0, 2.0, 3.0])
    assert s["median"] == 2.0 and s["n"] == 3 and s["max"] == 3.0


def test_time_repeated_counts_calls():
    calls = []
    t = time_repeated(lambda: calls.append(1), repeats=3, warmup=2)
    assert len(t) == 3 and len(calls) == 5


def test_result_file_has_provenance(tmp_path):
    r = BenchResult("x", "tiny", "fp32", "random", {"tok_s": 1.0})
    path = r.save(tmp_path)
    data = json.loads(path.read_text())
    for key in ("date", "commit", "hardware", "weights", "metrics"):
        assert key in data
    assert data["hardware"]["threads"] >= 1
