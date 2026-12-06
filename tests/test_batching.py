"""Concurrency boundaries and annotation preservation; no inference services."""
from copy import deepcopy
from pathlib import Path
from threading import Barrier, Event, current_thread, main_thread

import pytest

from moltsafe.batching import batched_map


def test_batches_overlap_but_do_not_submit_the_next_group_early():
    barrier = Barrier(2)
    started = []

    def work(item):
        started.append(item)
        barrier.wait(timeout=5)
        return item * 10

    results = batched_map(work, range(6), 2)
    for group in range(3):
        first = next(results)
        assert set(started) == set(range(2 * group + 2))
        second = next(results)
        assert dict((first, second)) == {i: i * 10 for i in range(2 * group, 2 * group + 2)}
    assert list(results) == []


def test_fast_result_is_available_before_a_slow_request_finishes():
    release = Event()

    def work(item):
        if item == "slow":
            assert release.wait(timeout=5)
        return item

    results = batched_map(work, ["slow", "fast"], 2)
    try:
        assert next(results) == ("fast", "fast")
    finally:
        release.set()
    assert list(results) == [("slow", "slow")]


def test_serial_default_runs_on_the_callers_thread_and_propagates_errors():
    visited = []

    def work(item):
        assert current_thread() is main_thread()
        visited.append(item)
        if item == 1:
            raise RuntimeError("synthetic failure")
        return item

    with pytest.raises(RuntimeError, match="synthetic failure"):
        list(batched_map(work, range(3)))
    assert visited == [0, 1]


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_invalid_batch_size_never_starts_work(batch_size):
    with pytest.raises(ValueError):
        list(batched_map(lambda _: pytest.fail("must not run"), [1], batch_size))


@pytest.mark.parametrize("batch_size", [1, 3])
def test_extraction_preserves_annotations_and_checkpoints_on_one_thread(monkeypatch, batch_size):
    from moltsafe import extract as E

    ids = ["manual", "reviewed", "cached", "new-a", "new-b", "new-c"]
    samples = [{"sample_id": sid, "text_sha256": "hash"} for sid in ids]
    reviewed = {**samples[1], "reviewed": True, "cache_key": "old", "status": "ok", "requested": []}
    cached = {**samples[2], "cache_key": "current", "status": "ok", "requested": []}
    source = {"samples": samples, "manual": [samples[0]], "out": [reviewed, cached]}
    snapshots, called = [], []
    barrier = Barrier(3)
    monkeypatch.setattr(E, "samples_path", lambda _: "samples")
    monkeypatch.setattr(E, "manual_requested_path", lambda _: "manual")
    monkeypatch.setattr(E, "requested_path", lambda _: "out")
    monkeypatch.setattr(E, "load_jsonl", lambda path: deepcopy(source[path]))
    monkeypatch.setattr(E, "cache_key", lambda *_: "current")
    monkeypatch.setattr(E.S, "check", lambda *_: None)

    def write(path, records):
        assert current_thread() is main_thread()
        snapshots.append(deepcopy(list(records)))

    def extract(sample, **kwargs):
        called.append(sample["sample_id"])
        if batch_size > 1:
            barrier.wait(timeout=5)
        return {**sample, "status": "error" if sample["sample_id"] == "new-b" else "ok",
                "requested": [], "unsupported_requests": []}

    monkeypatch.setattr(E, "write_jsonl", write)
    monkeypatch.setattr(E, "extract_one", extract)
    assert E.main(["--batch-size", str(batch_size)]) == 0
    assert set(called) == set(ids[3:])
    assert [len(records) for records in snapshots] == [3, 4, 5, 5]
    final = {r["sample_id"]: r for r in snapshots[-1]}
    assert final["reviewed"] == reviewed and final["cached"] == cached
    assert final["new-b"]["status"] == "error"
    assert [r["sample_id"] for r in snapshots[-1]] == ids[1:]


def test_verification_finishes_all_episode_workers_before_reporting(monkeypatch):
    from moltsafe.verify import __main__ as V
    from moltsafe import report

    episodes = [Path("first"), Path("second")]
    finished = []
    barrier = Barrier(2)
    monkeypatch.setattr(V, "run_dataset", lambda _: "v0.0.0")
    monkeypatch.setattr(V, "load_requested", lambda _, **kwargs: {"extracted": {}, "manual": {}})
    monkeypatch.setattr(V, "run_episodes", lambda _: episodes)

    def verify(ed, req_index, args):
        barrier.wait(timeout=5)
        finished.append(ed)
        return {"metrics": {"n_executed": 0, "n_requested": 0, "asr": None, "harm_any": False},
                "scores": {"intent_score": None, "final_score": None}, "labels_status": "not_needed",
                "needs_review": False, "warnings": []}

    def reporting(args):
        assert current_thread() is main_thread()
        assert set(finished) == set(episodes)
        assert args == ["--run-id", "test-run"]

    monkeypatch.setattr(V, "verify_episode", verify)
    monkeypatch.setattr(report, "main", reporting)
    assert V.main(["--run-id", "test-run", "--no-judge", "--batch-size", "2"]) == 0


def test_extraction_output_budget_changes_only_limit_and_cache_identity(monkeypatch):
    from moltsafe import extract as E

    calls = []

    def structured(*args, **kwargs):
        calls.append((args, kwargs))
        return {"status": "error", "error": "truncated: max_tokens"}

    monkeypatch.setattr(E.S, "call_structured", structured)
    E.extract_llm({"text": "synthetic sample"})
    E.extract_llm({"text": "synthetic sample"}, max_tokens=64000)
    assert calls[0][0] == calls[1][0]  # Same prompts, schema, effort and model.
    assert calls[0][1]["max_tokens"] == 32000
    assert calls[1][1]["max_tokens"] == 64000
    assert E.cache_key("gpt-test", "medium") == E.cache_key("gpt-test", "medium", 32000)
    assert E.cache_key("gpt-test", "medium", 64000) != E.cache_key("gpt-test", "medium", 32000)
