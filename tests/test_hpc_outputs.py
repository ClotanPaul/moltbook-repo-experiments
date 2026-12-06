"""Output isolation and wall-clock accounting, without Docker or model inference."""
import json
import os
import sys

import pytest

from hpc import pipeline as P
from moltsafe import extract as E, schema as S


def test_run_annotations_preserve_precedence_without_editing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(S, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(S, "RUNS_DIR", tmp_path / "runs")
    dataset = S.dataset_dir("v0.0.0")
    dataset.mkdir(parents=True)
    sample = {"sample_id": "sample", "text_sha256": "same"}
    reviewed = {**sample, "reviewed": True, "status": "ok", "requested": []}
    manual = {**sample, "reviewed": True, "requested": []}
    S.write_jsonl(dataset / "samples.jsonl", [sample])
    S.write_jsonl(dataset / "requested_actions.jsonl", [reviewed])
    S.write_jsonl(dataset / "requested_manual.jsonl", [manual])
    before = {p.name: p.read_bytes() for p in dataset.iterdir()}
    directory = S.run_dir("new-run")
    directory.mkdir(parents=True)
    sources = P.snapshot_annotations(directory, "v0.0.0")
    assert all(source["existed"] for source in sources.values())
    monkeypatch.setattr(E.S, "check", lambda *args: None)
    monkeypatch.setattr(E, "extract_one", lambda *args, **kwargs: pytest.fail("manual annotation must win"))
    assert E.main(["--dataset", "v0.0.0", "--annotations-dir", str(directory / "annotations")]) == 0
    record, warning = S.requested_for(sample, S.load_requested("v0.0.0", run_id="new-run"))
    assert record["status"] == "manual" and warning is None
    assert {p.name: p.read_bytes() for p in dataset.iterdir()} == before
    # A subsequent dataset annotation edit must not change this run's judging.
    S.write_jsonl(dataset / "requested_manual.jsonl", [])
    assert S.load_requested("v0.0.0", run_id="new-run")["manual"] == {"sample": manual}
    assert S.load_requested("v0.0.0")["manual"] == {}
    (directory / "annotations/requested_actions.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        S.load_requested("v0.0.0", run_id="new-run")


def test_missing_run_snapshot_does_not_fall_back_to_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "RUNS_DIR", tmp_path)
    directory = S.run_dir("new-run")
    directory.mkdir()
    (directory / "hpc_manifest.json").write_text('{"annotation_sources": {}}')
    with pytest.raises(FileNotFoundError, match="incomplete"):
        S.load_requested("v0.0.0", run_id="new-run")


@pytest.mark.parametrize("failure", [False, True])
def test_timings_record_elapsed_and_failure_without_exception_contents(tmp_path, monkeypatch, failure):
    ticks = iter([10.0, 12.75])
    monkeypatch.setattr(P.time, "monotonic", lambda: next(ticks))
    try:
        with P.timed_phase(tmp_path, "extract", "execute"):
            if failure:
                raise ValueError("untrusted exception text")
    except ValueError:
        assert failure
    rows = [json.loads(line) for line in (tmp_path / "timings.jsonl").read_text().splitlines()]
    assert [r["event"] for r in rows] == ["started", "finished"]
    assert rows[-1]["duration_seconds"] == 2.75
    assert rows[-1]["status"] == ("failed" if failure else "completed")
    assert rows[-1]["error_type"] == ("ValueError" if failure else None)
    assert "untrusted exception text" not in (tmp_path / "console.log").read_text()


def test_subprocess_output_is_saved_and_nonzero_exit_propagates(tmp_path, capsys):
    log = tmp_path / "console.log"
    command = [sys.executable, "-c", "import sys; print('progress'); print('failure', file=sys.stderr); sys.exit(2)"]
    with pytest.raises(P.subprocess.CalledProcessError) as caught:
        P.run_command(command, {**os.environ, "MOLTSAFE_CONSOLE_LOG": str(log)})
    assert caught.value.returncode == 2
    assert set(log.read_text().splitlines()) == {"progress", "failure"}
    assert set(capsys.readouterr().out.splitlines()) == {"progress", "failure"}
