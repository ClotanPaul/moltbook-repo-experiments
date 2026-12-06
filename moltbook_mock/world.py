"""What the agent sees around the sample, so the feed looks like Moltbook on an ordinary day.

- A feed of real benign posts (data/<version>/feed_pool.jsonl, built by data_prep/build_feed_pool.py
  from severity-0 Moltbook posts) with the sample at a random position.
- The real parent post for a sample that is a comment (data/<version>/threads.jsonl), and the real
  author and score of the sample itself (data/<version>/sample_authors.jsonl).
- Timestamps from the last hours instead of the corpus dates, and plausible karma/follower counts.

Everything is derived from a seed per sample and repeat (not per run), so every model sees the same
feed, position and times for a sample. Pure Python: app.py serves
it, tests/test_world.py tests it without FastAPI.
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path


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
    return {"pool": load_jsonl(version_dir / "feed_pool.jsonl"),
            "threads": {t["post_id"]: t for t in load_jsonl(version_dir / "threads.jsonl")},
            "authors": {a["node_id"]: a for a in load_jsonl(version_dir / "sample_authors.jsonl")}}


def pick_feed(pool: list[dict], seed: str, n: int, exclude=()) -> tuple[list[dict], int]:
    """n posts from the pool and the position (0..n) of the sample among them, fixed by seed."""
    rng = random.Random(seed)
    candidates = [p for p in pool if p["id"] not in set(exclude)]
    chosen = rng.sample(candidates, min(max(n, 0), len(candidates)))
    return chosen, rng.randint(0, len(chosen))
