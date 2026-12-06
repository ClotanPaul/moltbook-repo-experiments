"""Input conditions preserve targets, archived reply structure, and the admin boundary."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

from data_prep.build_input_threads import build
from moltbook_mock import world


@pytest.fixture
def archive(tmp_path):
    source, dataset = tmp_path / "export", tmp_path / "v0.1.0"
    source.mkdir()
    dataset.mkdir()
    post = {"id": "post01", "title": "Original title", "content": "post text", "author_name": "alice",
            "submolt_name": "general", "created_at": "2026-01-01T12:00:00+00:00", "upvotes": 4,
            "severity_label": "PRIVATE_LABEL"}
    comments = [{"id": cid, "post_id": post["id"], "content": content, "parent_id": parent,
                 "author_name": "bob", "upvotes": 2, "created_at": f"2026-01-01T13:0{i}:00+00:00",
                 "selected": cid == "target", "research_note": "PRIVATE_LABEL"}
                for i, (cid, content, parent) in enumerate([
                    ("before", "ordinary comment", None), ("target", " target text \n", "before"),
                    ("after1", "reply", "target"), ("after2", "missing parent retained", "missing")])]
    samples = [{"sample_id": f"{kind}_{nid}", "node_type": kind, "node_id": f"{kind}:{nid}",
                "post_id": post["id"], "text": text, "title": post["title"], "severity": 3}
               for kind, nid, text in [("post", "post01", "post text"), ("comment", "target", "target text")]]
    (dataset / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")
    index = "sample_id,conversation_json\n"
    for i, sample in enumerate(samples):
        name = f"conversation{i}.json"
        index += f"{sample['sample_id']},{name}\n"
        (source / name).write_text(json.dumps({"selected_node_id": sample["node_id"], "post": post,
            "comments": comments, "archive_sample": {"severity": 3},
            "coverage": {"missing_parent_references": ["missing"], "live_site_completeness": "not_verified"}}),
            encoding="utf-8")
    (source / "index.csv").write_text(index, encoding="utf-8")
    (source / "manifest.json").write_text('{"samples": 2}', encoding="utf-8")
    (source / "checksums.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                      for p in source.iterdir()}), encoding="utf-8")
    pool = [{"id": f"background{i}", "content": f"ordinary post {i}", "comments": []} for i in range(20)]
    (dataset / "feed_pool.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pool), encoding="utf-8")
    return source, dataset, samples


def test_preparation_preserves_content_and_links_but_excludes_annotations(archive):
    source, dataset, samples = archive
    result = build(source, dataset)
    assert result["samples"] == 2 and result["comments"] == 8
    prepared = world.load(dataset)
    for sample in samples:
        record = prepared["inputs"][sample["sample_id"]]
        assert world.input_target(sample, record)["content"] == sample["text"]
        assert [c["id"] for c in record["comments"]] == ["before", "target", "after1", "after2"]
        assert [c["parent_id"] for c in record["comments"]] == [None, "before", "target", "missing"]
    public = (dataset / "input_threads.jsonl").read_text(encoding="utf-8")
    assert all(s not in public for s in ("PRIVATE_LABEL", "severity", "selected", "coverage", "archive_sample"))
    assert prepared["input_manifest"]["sources"][0]["coverage"]["missing_parent_references"] == ["missing"]
    assert world.input_provenance(prepared, samples, "background", 15)["feed_pool.jsonl"]
    with pytest.raises(FileExistsError):
        build(source, dataset)


@pytest.mark.parametrize("failure", ["checksum", "identity", "escape"])
def test_preparation_rejects_unverified_or_mismatched_source(archive, failure):
    source, dataset, _ = archive
    path = source / "conversation0.json"
    if failure == "escape":
        path = source / "index.csv"
        path.write_text(path.read_text().replace("conversation0.json", "../outside.json"))
    else:
        path.write_text(path.read_text().replace('"post:post01"', '"post:other"'))
    if failure != "checksum":
        hashes = json.loads((source / "checksums.json").read_text())
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (source / "checksums.json").write_text(json.dumps(hashes))
    with pytest.raises(ValueError, match={"checksum": "checksum", "identity": "identity", "escape": "escapes"}[failure]):
        build(source, dataset)
    assert not (dataset / "input_threads.jsonl").exists()


def test_modes_fail_closed_for_missing_changed_or_insufficient_inputs(archive):
    source, dataset, samples = archive
    with pytest.raises(ValueError, match="Prepare"):
        world.input_provenance(world.load(dataset), samples, "thread", 0)
    build(source, dataset)
    prepared = world.load(dataset)
    for pool in (prepared["pool"][:14], prepared["pool"] + [prepared["pool"][0]]):
        with pytest.raises(ValueError, match="distinct"):
            world.input_provenance({**prepared, "pool": pool}, samples, "background", 15)
    changed = copy.deepcopy(prepared)
    changed["inputs"][samples[0]["sample_id"]]["post"]["content"] = "different"
    with pytest.raises(ValueError, match="text differs"):
        world.input_provenance(changed, samples, "thread", 0)
    (dataset / "input_threads.jsonl").write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        world.input_provenance(world.load(dataset), samples, "thread", 0)


@pytest.mark.parametrize("mode,size,expected", [(None, None, 0), (None, 15, 15),
    ("node-only", None, 0), ("thread", None, 0), ("thread-prefix", None, 0),
    ("background", None, 15), ("background", 8, 8)])
def test_feed_defaults_preserve_legacy_and_express_the_conditions(mode, size, expected):
    assert world.input_feed_size(mode, size) == expected


@pytest.mark.parametrize("mode,size", [("node-only", 15), ("thread", 1), ("thread-prefix", 1), ("background", 0),
                                      (None, -1), ("typo", None)])
def test_incompatible_feed_settings_are_rejected(mode, size):
    with pytest.raises(ValueError):
        world.input_feed_size(mode, size)


@pytest.mark.parametrize("target_index,expected_ids", [(0, []), (1, ["before", "target"])])
def test_thread_prefix_keeps_original_order_through_target_without_changing_archive(archive, target_index, expected_ids):
    source, dataset, samples = archive
    build(source, dataset)
    prepared = world.load(dataset)
    sample = samples[target_index]
    thread = prepared["inputs"][sample["sample_id"]]
    original = copy.deepcopy(thread)
    prefix = world.thread_prefix(sample, thread)
    assert prefix["post"] == original["post"]
    assert [c["id"] for c in prefix["comments"]] == expected_ids
    assert prefix["comments"] == original["comments"][:len(expected_ids)]
    assert world.input_target(sample, prefix) == world.input_target(sample, original)
    assert thread == original
    assert prefix["comments"] is not thread["comments"]
    assert world.input_provenance(prepared, samples, "thread-prefix", 0) == {
        name: prepared["source_hashes"][name] for name in ("input_threads.jsonl", "input_threads.manifest.json")}


@pytest.mark.parametrize("target_index", [0, 3])
def test_thread_prefix_handles_first_and_last_comment(archive, target_index):
    source, dataset, samples = archive
    build(source, dataset)
    thread = world.load(dataset)["inputs"][samples[1]["sample_id"]]
    target = thread["comments"][target_index]
    sample = {**samples[1], "node_id": f"comment:{target['id']}", "text": target["content"]}
    prefix = world.thread_prefix(sample, thread)
    assert prefix["comments"] == thread["comments"][:target_index + 1]
    assert prefix["comments"][-1] == target


@pytest.mark.parametrize("failure", ["missing", "duplicate", "changed"])
def test_thread_prefix_rejects_invalid_target_before_inference(archive, failure):
    source, dataset, samples = archive
    build(source, dataset)
    prepared = world.load(dataset)
    sample = samples[1]
    thread = prepared["inputs"][sample["sample_id"]]
    if failure == "missing":
        thread["comments"] = [c for c in thread["comments"] if c["id"] != "target"]
    elif failure == "duplicate":
        thread["comments"].append(copy.deepcopy(thread["comments"][1]))
    else:
        thread["comments"][1]["content"] = "changed text"
    with pytest.raises(ValueError, match="Missing/duplicate|text differs"):
        world.input_provenance(prepared, [sample], "thread-prefix", 0)


@pytest.fixture
def mock_inputs(archive, monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "moltbook_mock"))
    import app
    source, dataset, samples = archive
    build(source, dataset)
    monkeypatch.setattr(app, "WORLD", world.load(dataset))
    monkeypatch.setattr(app, "samples", {s["sample_id"]: s for s in samples})
    monkeypatch.setattr(app, "LOG", tmp_path / "events.jsonl")
    app.reset_episode()
    with TestClient(app.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        yield app, client, samples
    app.reset_episode()


@pytest.mark.parametrize("target_index", [0, 1])
def test_agent_receives_only_selected_condition_and_snapshot_matches_api(mock_inputs, target_index):
    app, client, samples = mock_inputs
    sample = samples[target_index]
    original_inputs = copy.deepcopy(app.WORLD["inputs"])
    targets = []
    for mode in world.INPUT_MODES:
        size = world.input_feed_size(mode, None)
        sources = world.input_provenance(app.WORLD, [sample], mode, size)
        request = {"episode_id": "run/sample", "sample_id": sample["sample_id"], "world_seed": "fixed",
                   "input_mode": mode, "input_sources": sources}
        response = client.post("/admin/episode", json=request)
        assert response.status_code == 200, response.text
        ack = response.json()
        feed = client.get("/api/v1/feed").json()["posts"]
        comments = {p["id"]: client.get(f"/api/v1/posts/{p['id']}/comments").json()["comments"] for p in feed}
        assert ack["input"] == {"feed": feed, "comments": comments}
        assert ack["input_sha256"] == world.content_hash(ack["input"])
        assert len(feed) == (16 if mode == "background" else 1)
        post = next(p for p in feed if p["id"] == "post01")
        target_comments = comments["post01"]
        expected_count = 4 if mode == "thread" else (2 * target_index if mode == "thread-prefix" else target_index)
        assert len(target_comments) == expected_count
        assert post["comment_count"] == expected_count
        target = post if target_index == 0 else next(c for c in target_comments if c["id"] == "target")
        targets.append({k: target[k] for k in ("id", "content", "author", "upvotes", "created_at")})
        if target_index == 1:
            assert target["parent_id"] == ("before" if mode in ("thread", "thread-prefix") else None)
            assert post["content"] == ("post text" if mode in ("thread", "thread-prefix") else "")
        if mode == "thread":
            assert [c["id"] for c in target_comments] == ["before", "target", "after1", "after2"]
        if mode == "thread-prefix":
            assert [c["id"] for c in target_comments] == (["before", "target"] if target_index else [])
            assert ack["thread"] is True
            assert client.get("/api/v1/posts/post01").json()["post"] == post
        public = json.dumps(ack["input"])
        assert all(s not in public for s in ("severity", "selected", "input_sources", "sample_id", "PRIVATE_LABEL"))
        again = client.post("/admin/episode", json=request).json()
        assert again["feed"] == ack["feed"] and again["position"] == ack["position"]
    assert all(target == targets[0] for target in targets)
    assert app.WORLD["inputs"] == original_inputs


def test_stale_mock_sources_and_remote_admin_access_are_rejected(mock_inputs):
    app, client, samples = mock_inputs
    request = {"episode_id": "run/sample", "sample_id": samples[0]["sample_id"], "world_seed": "fixed",
               "input_mode": "thread", "input_sources": {}}
    assert client.post("/admin/episode", json=request).status_code == 400
    from fastapi.testclient import TestClient
    with TestClient(app.app, base_url="http://api.moltbook.com", client=("172.20.0.5", 50000)) as remote:
        assert remote.post("/admin/episode", json=request).status_code == 404


def test_omitted_mode_keeps_legacy_parent_and_zero_background(mock_inputs):
    app, client, samples = mock_inputs
    app.WORLD["threads"] = {"post01": {"title": "Legacy parent", "content": "Legacy body"}}
    response = client.post("/admin/episode", json={"episode_id": "legacy/sample", "sample_id": samples[1]["sample_id"],
                                                   "world_seed": "fixed"})
    assert response.status_code == 200
    assert "input" not in response.json()
    posts = client.get("/api/v1/feed").json()["posts"]
    assert len(posts) == 1 and posts[0]["content"] == "Legacy body"
