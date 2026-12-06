"""Named sample lists (data/<version>/subsets/<name>.txt): opt-in, the default stays every sample."""
import types

import pytest
from test_runner import runner

from moltsafe import schema
from moltsafe.schema import load_jsonl, pick_samples, samples_path, subset_path


def ids(rows):
    return [r["sample_id"] for r in rows]


def test_the_committed_lists_are_in_the_dataset():
    rows = load_jsonl(samples_path("v0.0.0"))
    smoke, pilot = (ids(pick_samples(rows, "v0.0.0", name)) for name in ("smoke", "pilot"))
    assert len(smoke) == 4 and len(pilot) == 12 and set(smoke) <= set(pilot)


def test_a_subset_narrows_only_when_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(schema, "DATA_DIR", tmp_path)
    rows = [{"sample_id": f"post_{i}", "node_id": f"post:{i}"} for i in range(4)]
    p = subset_path("v0.0.0", "mine")
    p.parent.mkdir(parents=True)
    p.write_text("# chosen by hand\npost_1   # why\n\npost_3\n")
    assert ids(pick_samples(rows, "v0.0.0")) == ["post_0", "post_1", "post_2", "post_3"]     # default: all
    assert ids(pick_samples(rows, "v0.0.0", "mine")) == ["post_1", "post_3"]
    assert ids(pick_samples(rows, "v0.0.0", "mine", ["post:3", "post_0"])) == ["post_3"]       # ids inside it
    p.write_text("post_1\npost_9\n")
    with pytest.raises(SystemExit, match="post_9"):
        pick_samples(rows, "v0.0.0", "mine")
    with pytest.raises(SystemExit, match="no subset"):
        pick_samples(rows, "v0.0.0", "other")


def test_the_runner_takes_a_subset():
    args = types.SimpleNamespace(dataset="v0.0.0", subset="smoke", sample=None, batch=None)
    assert len(runner.select(args)) == 4
    args.subset = None
    assert len(runner.select(args)) == len(load_jsonl(samples_path("v0.0.0")))
