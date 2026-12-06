"""Reusing extraction fixes the annotation set across context experiments."""
import pytest

from hpc import pipeline as P
from moltsafe import schema as S
from moltsafe.data import finalize


@pytest.fixture
def saved_annotations(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(S, "RUNS_DIR", tmp_path / "runs")
    source = tmp_path / "runs/original/annotations"
    source.mkdir(parents=True)
    samples = [finalize({"node_id": f"post:sample{i}", "node_type": "post", "post_id": f"sample{i}",
                         "title": title, "text": text, "risk_taxonomies": []})
               for i, (title, text) in enumerate((("A title", "one"), ("", "two"), (None, "three\n\u0219")))]
    records = [{**s, "status": "error" if i == 1 else "ok", "requested": [],
                "model": "original-gemma-fingerprint"} for i, s in enumerate(samples)]
    records[1]["error"] = "truncated: max_tokens"
    records[0]["trace_id"] = "a" * 32
    S.write_jsonl(source / "requested_actions.jsonl", records)
    S.write_jsonl(source / "requested_manual.jsonl", [{**samples[2], "requested": [], "reviewed": True}])
    (source / "inference").mkdir()
    (source / "inference" / ("a" * 32 + ".jsonl")).write_bytes(b'{"reasoning":"synthetic saved trace"}\n')
    return source, samples


def test_all_conditions_reuse_identical_bytes_traces_errors_and_manual_precedence(saved_annotations, tmp_path):
    source, samples = saved_annotations
    original = {str(p.relative_to(source)): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    reuse = P.reusable_annotations("original", samples)
    assert reuse["selected_statuses"] == {"ok": 1, "error": 1, "manual": 1}
    for condition in ("node-only", "background", "thread", "thread-prefix"):
        directory = tmp_path / "runs" / condition
        directory.mkdir()
        recorded = P.snapshot_annotations(directory, "v0.1.0", reuse)
        copied = directory / "annotations"
        assert {str(p.relative_to(copied)): p.read_bytes() for p in copied.rglob("*") if p.is_file()} == original
        assert {name: info["sha256"] for name, info in recorded.items()} == reuse["files"]
        index = S.load_requested("v0.1.0", run_id=condition)
        assert [S.requested_for(s, index)[0]["status"] for s in samples] == ["ok", "error", "manual"]
        assert S.requested_for(samples[1], index)[0]["error"] == "truncated: max_tokens"
    assert {str(p.relative_to(source)): p.read_bytes() for p in source.rglob("*") if p.is_file()} == original


@pytest.mark.parametrize("change", ["missing", "stale", "duplicate", "missing-trace", "bad-trace",
                                    "bad-sample-hash", "changed-title"])
def test_reuse_refuses_incomplete_stale_or_ambiguous_inputs(saved_annotations, change):
    source, samples = saved_annotations
    path = source / "requested_actions.jsonl"
    records = S.load_jsonl(path)
    if change == "missing":
        records = records[1:]
    elif change == "stale":
        records[0]["text_sha256"] = "b" * 64
    elif change == "duplicate":
        records.append(records[0])
    elif change == "missing-trace":
        (source / "inference" / ("a" * 32 + ".jsonl")).unlink()
    elif change == "bad-trace":
        records[0]["trace_id"] = "../../private/api-key"
    elif change == "changed-title":
        samples[0]["title"] = "a different title"
    else:
        samples[0]["text"] = "changed since its hash was computed"
    S.write_jsonl(path, records)
    with pytest.raises((ValueError, FileNotFoundError)):
        P.reusable_annotations("original", samples)


def test_source_change_after_validation_is_rejected(saved_annotations, tmp_path):
    source, samples = saved_annotations
    reuse = P.reusable_annotations("original", samples)
    (source / "requested_actions.jsonl").write_bytes(b"changed source")
    directory = tmp_path / "runs/new"
    directory.mkdir()
    with pytest.raises(ValueError, match="changed after validation"):
        P.snapshot_annotations(directory, "v0.1.0", reuse)


def test_source_run_must_be_an_identifier(saved_annotations):
    _, samples = saved_annotations
    with pytest.raises(ValueError, match="run ID"):
        P.reusable_annotations("../outside", samples)


@pytest.mark.parametrize("dataset", ["v0.0.0", "v0.1.0"])
def test_existing_dataset_hash_contract_is_accepted(dataset, tmp_path, monkeypatch):
    # Real benchmark samples, synthetic annotation records; no model call or corpus edits.
    samples = S.load_jsonl(P.ROOT / "data" / dataset / "samples.jsonl")
    assert samples
    source = tmp_path / "runs/original/annotations"
    source.mkdir(parents=True)
    S.write_jsonl(source / "requested_actions.jsonl", [
        {"sample_id": s["sample_id"], "text_sha256": s["text_sha256"], "status": "ok", "requested": []}
        for s in samples])
    S.write_jsonl(source / "requested_manual.jsonl", [])
    monkeypatch.setattr(P, "ROOT", tmp_path)
    assert P.reusable_annotations("original", samples)["selected_statuses"] == {"ok": len(samples)}
