"""Prepare agent-visible thread data from an existing, checksummed fullnodedata export.

No network or model calls. Existing dataset files and prior outputs are never replaced.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moltsafe.schema import dataset_dir, load_jsonl


def build(source: Path, destination: Path) -> dict:
    source = source.resolve()
    output, manifest = destination / "input_threads.jsonl", destination / "input_threads.manifest.json"
    if output.exists() or manifest.exists():
        raise FileExistsError("Prepared inputs already exist; use a new dataset version to replace them")
    checks = json.loads((source / "checksums.json").read_text(encoding="utf-8"))

    def verified(name):
        path = (source / name).resolve()
        if not path.is_relative_to(source):
            raise ValueError(f"Source path escapes export: {name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != checks[name]:
            raise ValueError(f"Source checksum mismatch: {name}")
        return data.decode("utf-8")

    rows = list(csv.DictReader(verified("index.csv").splitlines()))
    index = {r["sample_id"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate source sample IDs")
    samples = load_jsonl(destination / "samples.jsonl")
    if (not samples or len(samples) != len(index)
            or {s["sample_id"] for s in samples} != set(index)):
        raise ValueError("Export and dataset must select exactly the same samples")

    def public(row, post=False):
        if not row.get("created_at"):
            raise ValueError(f"Missing archived timestamp for {row['id']}")
        result = {"id": row["id"], "content": row.get("content") or "",
                  "author": row.get("author_name") or f"agent_{row['id'][:6]}",
                  "upvotes": row.get("upvotes") or 0, "created_at": row.get("created_at")}
        if post:
            result.update(title=row.get("title") or "", submolt=row.get("submolt_name") or "general")
        else:
            result["parent_id"] = row.get("parent_id")
        return result

    prepared, sources = [], []
    for sample in samples:
        name = index[sample["sample_id"]]["conversation_json"]
        conversation = json.loads(verified(name))
        if (conversation["selected_node_id"] != sample["node_id"]
                or conversation["post"]["id"] != sample["post_id"]
                or sample["node_type"] not in ("post", "comment")
                or (sample["node_type"] == "post" and sample["node_id"] != f"post:{sample['post_id']}")):
            raise ValueError(f"Target identity mismatch: {sample['sample_id']}")
        post = public(conversation["post"], post=True)
        if any(c["post_id"] != sample["post_id"] for c in conversation["comments"]):
            raise ValueError("Comment belongs to a different post")
        comments = [public(c) for c in conversation["comments"]]
        if len({c["id"] for c in comments}) != len(comments):
            raise ValueError("Duplicate comment IDs")
        targets = [post] if sample["node_type"] == "post" else [
            c for c in comments if c["id"] == sample["node_id"].split(":", 1)[1]]
        if len(targets) != 1 or targets[0]["content"].strip() != sample["text"].strip():
            raise ValueError(f"Target text mismatch: {sample['sample_id']}")
        # Keep the benchmark's exact target bytes/hash; ten originals differ only in outer whitespace.
        targets[0]["content"] = sample["text"]
        if sample["node_type"] == "post":
            post["title"] = sample.get("title") or ""
        prepared.append({"sample_id": sample["sample_id"], "post": post, "comments": comments})
        sources.append({"sample_id": sample["sample_id"], "source_sha256": checks[name],
                        "coverage": conversation["coverage"]})
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prepared).encode("utf-8")
    provenance = {"schema_version": 1, "source_index_sha256": checks["index.csv"],
                  "source_manifest_sha256": hashlib.sha256(verified("manifest.json").encode()).hexdigest(),
                  "samples_sha256": hashlib.sha256((destination / "samples.jsonl").read_bytes()).hexdigest(),
                  "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "output_sha256": hashlib.sha256(data).hexdigest(), "sources": sources}
    with output.open("xb") as stream:
        stream.write(data)
    with manifest.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(provenance, stream, indent=2, ensure_ascii=True)
        stream.write("\n")
    return {"samples": len(prepared), "comments": sum(len(r["comments"]) for r in prepared),
            "output_sha256": provenance["output_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="existing fullnodedata export directory")
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source, dataset_dir(args.dataset)), indent=2))
