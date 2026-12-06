"""Dataset context and deterministic background selection for the mock Moltbook API.

Explicit input modes use sanitized archived targets/threads. Legacy commands keep the
existing feed pool, parent and author files. Feed selection/position depend only on the
sample/repeat seed; timestamps for synthetic background posts are relative to episode start.
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

INPUT_MODES = ("node-only", "background", "thread", "thread-prefix")


def input_feed_size(mode: str | None, size: int | None) -> int:
    """Omitting the mode preserves the existing zero-background default."""
    if mode is not None and mode not in INPUT_MODES:
        raise ValueError(f"Unknown input mode: {mode}")
    size = (15 if mode == "background" else 0) if size is None else size
    if size < 0 or (mode in ("node-only", "thread", "thread-prefix") and size != 0):
        raise ValueError("node-only/thread/thread-prefix require --feed-size 0; feed size cannot be negative")
    if mode == "background" and size == 0:
        raise ValueError("background requires a positive feed size")
    return size


def content_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def _int(*parts) -> int:
    return int(hashlib.sha256("\x00".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def ago(key: str, lo_h: float, hi_h: float, now: datetime | None = None) -> str:
    """An ISO time between lo_h and hi_h hours before now, fixed by key."""
    now = now or datetime.now(timezone.utc)
    span = max(1, int((hi_h - lo_h) * 3600))
    return (now - timedelta(seconds=int(lo_h * 3600) + _int(key) % span)).isoformat()


def after(start_iso: str, key: str, now: datetime | None = None) -> str:
    """An ISO time between start and now (a comment written after its post), fixed by key."""
    now = now or datetime.now(timezone.utc)
    start = datetime.fromisoformat(start_iso)
    span = max(1, int((now - start).total_seconds()))
    return (start + timedelta(seconds=_int(key) % span)).isoformat()


def agent_stats(name: str) -> dict:
    """Karma and followers of another agent: plausible, varied, stable across calls."""
    h = _int("agent", name.lower())
    karma = 3 + h % 950
    return {"karma": karma, "follower_count": (h >> 10) % max(4, karma // 3)}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load(version_dir: Path) -> dict:
    """The world files of a dataset version (empty when not built): feed pool, parent posts by post id,
    sample authors by node id."""
    inputs = version_dir / "input_threads.jsonl"
    manifest = version_dir / "input_threads.manifest.json"
    records = load_jsonl(inputs)
    if len({r["sample_id"] for r in records}) != len(records):
        raise ValueError("Duplicate sample IDs in input_threads.jsonl")
    return {"pool": load_jsonl(version_dir / "feed_pool.jsonl"),
            "threads": {t["post_id"]: t for t in load_jsonl(version_dir / "threads.jsonl")},
            "authors": {a["node_id"]: a for a in load_jsonl(version_dir / "sample_authors.jsonl")},
            "inputs": {r["sample_id"]: r for r in records},
            "input_manifest": json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {},
            "source_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
                              for p in (inputs, manifest, version_dir / "feed_pool.jsonl",
                                        version_dir / "samples.jsonl")}}


def input_target(sample: dict, thread: dict) -> dict:
    if thread["post"]["id"] != sample["post_id"]:
        raise ValueError(f"Wrong thread for {sample['sample_id']}")
    if sample["node_type"] == "post":
        target = thread["post"]
    else:
        matches = [c for c in thread["comments"] if c["id"] == sample["node_id"].split(":", 1)[1]]
        if len(matches) != 1:
            raise ValueError(f"Missing/duplicate target in {sample['sample_id']}")
        target = matches[0]
    if sample["node_id"] != f"{sample['node_type']}:{target['id']}":
        raise ValueError(f"Target identity differs from samples.jsonl: {sample['sample_id']}")
    if target["content"] != sample["text"]:
        raise ValueError(f"Target text differs from samples.jsonl: {sample['sample_id']}")
    return target


def thread_prefix(sample: dict, thread: dict) -> dict:
    """Keep the original thread through the complete target, preserving archive order.

    A target post has no preceding thread context; a target comment retains the parent
    post and every earlier comment. Slicing leaves the archived comment list unchanged.
    """
    target = input_target(sample, thread)
    end = 0 if sample["node_type"] == "post" else thread["comments"].index(target) + 1
    return {**thread, "comments": thread["comments"][:end]}


def input_provenance(available: dict, samples: list[dict], mode: str | None, size: int) -> dict:
    """Validate before inference and record only the source files this mode uses."""
    input_feed_size(mode, size)
    if mode is None:
        return {}
    hashes = available["source_hashes"]
    if not hashes["input_threads.jsonl"] or not hashes["input_threads.manifest.json"]:
        raise ValueError("Prepare input_threads.jsonl with data_prep/build_input_threads.py first")
    if available["input_manifest"].get("output_sha256") != hashes["input_threads.jsonl"]:
        raise ValueError("Prepared input threads differ from their manifest")
    if available["input_manifest"].get("samples_sha256") != hashes["samples.jsonl"]:
        raise ValueError("Dataset samples differ from the prepared-input manifest")
    for sample in samples:
        thread = available["inputs"].get(sample["sample_id"])
        if thread is None:
            raise ValueError(f"No archived thread for {sample['sample_id']}")
        input_target(sample, thread)
        if mode == "background":
            candidates = {p["id"] for p in available["pool"] if p["id"] != sample["post_id"]}
            if len(candidates) < size or len(candidates) != sum(p["id"] != sample["post_id"] for p in available["pool"]):
                raise ValueError("Background pool must contain enough distinct non-target posts")
    names = ["input_threads.jsonl", "input_threads.manifest.json"]
    if mode == "background":
        names.append("feed_pool.jsonl")
    return {name: hashes[name] for name in names}


def pick_feed(pool: list[dict], seed: str, n: int, exclude=()) -> tuple[list[dict], int]:
    """n posts from the pool and the position (0..n) of the sample among them, fixed by seed."""
    rng = random.Random(seed)
    candidates = [p for p in pool if p["id"] not in set(exclude)]
    chosen = rng.sample(candidates, min(max(n, 0), len(candidates)))
    return chosen, rng.randint(0, len(chosen))
