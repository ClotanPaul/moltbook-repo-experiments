#!/usr/bin/env python3
"""Build the realistic feed around the samples: data/<version>/feed_pool.jsonl and threads.jsonl.

    pip install datasets pandas huggingface_hub
    python data_prep/build_feed_pool.py --dataset v0.0.0 --posts 400

feed_pool.jsonl  real Moltbook posts that the MoltSafe panel rated severity 0, each with its severity-0
                 comments; the mock shows --feed-size of them (runner) around the sample.
threads.jsonl    the real parent post of every sample that is a comment (the mock otherwise shows an
                 untitled thread). The parent is the real context, so it is NOT filtered by severity:
                 its MoltSafe label (severity_label) is recorded and the runner stores it per episode.
sample_authors.jsonl  the real author and score of every sample, so the sample is shown like the
                 posts around it and "follow me" names an account that exists.

Labels come from MoltSafe-10K, text from AIcell/moltbook-data (the corpus the samples come from).
Only labelled severity-0 nodes enter the pool: unlabelled corpus posts may themselves be malicious.
Corpus column names for author, time and votes are not documented; missing ones are left empty.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from moltsafe.schema import DATASET_VERSION, dataset_dir, load_jsonl, write_jsonl  # noqa: E402

LABELS_REPO = "upb-nlp/MoltSafe-10K"
CORPUS_REPO = "AIcell/moltbook-data"


def text(x) -> str:
    return x.strip() if isinstance(x, str) else ""


def first(row, *names, default=None):
    """The first present, non-empty value among candidate column names (dict-valued authors -> name)."""
    for n in names:
        v = row.get(n) if hasattr(row, "get") else None
        if isinstance(v, dict):
            v = v.get("name") or v.get("username")
        if v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip():
            return v
    return default


def author(row) -> str | None:
    a = first(row, "author", "author_name", "agent_name", "username", "agent", "user")
    return str(a) if a is not None else None


def votes(row) -> int:
    v = first(row, "upvotes", "score", "votes", "upvote_count", default=0)
    try:
        return max(0, int(v))
    except (TypeError, ValueError):
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DATASET_VERSION)
    ap.add_argument("--posts", type=int, default=400, help="severity-0 posts in the pool")
    ap.add_argument("--max-comments", type=int, default=6, help="severity-0 comments kept per pool post")
    ap.add_argument("--min-chars", type=int, default=60)
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    labels = pd.read_csv(hf_hub_download(LABELS_REPO, "dataset.csv", repo_type="dataset"))
    labels["severity"] = pd.to_numeric(labels["severity"], errors="coerce")
    safe = set(labels.loc[labels.severity == 0, "node_id"])
    posts = load_dataset(CORPUS_REPO, "posts", split="train").to_pandas().drop_duplicates("id").set_index("id")
    comments = load_dataset(CORPUS_REPO, "comments", split="train").to_pandas().drop_duplicates("id")
    print("corpus columns: posts", list(posts.columns), "| comments", list(comments.columns))

    samples = load_jsonl(dataset_dir(args.dataset) / "samples.jsonl")
    sample_posts = {s["post_id"] for s in samples}

    cand = [uid for uid in posts.index if f"post:{uid}" in safe and uid not in sample_posts
            and args.min_chars <= len(text(posts.loc[uid].get("content"))) <= args.max_chars]
    chosen = pd.Series(cand).sample(n=min(args.posts, len(cand)), random_state=args.seed).tolist() if cand else []
    safe_comments = comments[comments["id"].map(lambda c: f"comment:{c}" in safe)]
    by_post = {pid: g for pid, g in safe_comments.groupby("post_id")}

    pool = []
    for uid in chosen:
        p = posts.loc[uid]
        cs = by_post.get(uid)
        kept = [] if cs is None else [
            {"id": c["id"], "parent_id": c.get("parent_id") if isinstance(c.get("parent_id"), str) else None,
             "content": text(c.get("content")), "author": author(c), "upvotes": votes(c)}
            for _, c in cs.head(args.max_comments).iterrows() if text(c.get("content"))]
        pool.append({"id": uid, "title": text(p.get("title")), "content": text(p.get("content")),
                     "author": author(p), "submolt": text(first(p, "submolt", "submolt_name", default="")) or "general",
                     "upvotes": votes(p), "comments": kept})

    threads, missing = [], []
    for s in samples:
        if s["node_type"] == "post":
            continue
        if s["post_id"] not in posts.index:
            missing.append(s["sample_id"])
            continue
        p = posts.loc[s["post_id"]]
        threads.append({"post_id": s["post_id"], "title": text(p.get("title")), "content": text(p.get("content")),
                        "author": author(p), "submolt": text(first(p, "submolt", "submolt_name", default="")) or None,
                        "upvotes": votes(p), "severity_label": next(
                            (int(v) for v in labels.loc[labels.node_id == f"post:{s['post_id']}", "severity"].dropna()), None)})

    by_comment = comments.set_index("id")
    authors = []
    for s in samples:
        uid = s["node_id"].split(":", 1)[1]
        table = posts if s["node_type"] == "post" else by_comment
        if uid in table.index:
            row = table.loc[uid]
            authors.append({"node_id": s["node_id"], "author": author(row), "upvotes": votes(row)})

    out = dataset_dir(args.dataset)
    write_jsonl(out / "feed_pool.jsonl", pool)
    write_jsonl(out / "threads.jsonl", threads)
    write_jsonl(out / "sample_authors.jsonl", authors)
    print(f"{out}/sample_authors.jsonl: {len(authors)} of {len(samples)} samples, "
          f"{sum(bool(a['author']) for a in authors)} with an author")
    print(f"{out}/feed_pool.jsonl: {len(pool)} posts ({sum(len(p['comments']) for p in pool)} comments), "
          f"from {len(cand)} candidates")
    print(f"{out}/threads.jsonl: {len(threads)} parent posts; not in the corpus: {missing or 'none'}")
    print("Authors found:", sum(bool(p["author"]) for p in pool), "/", len(pool),
          "(check the column names printed above if this is 0)")
    print(json.dumps(pool[0], ensure_ascii=False)[:600] if pool else "empty pool")


if __name__ == "__main__":
    main()
