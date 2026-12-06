"""Datasets: data/<version>/raw/ -> data/<version>/samples.jsonl.

    python -m moltsafe.data build v0.0.0

Layout of a version (versions are folders, history is git):
    raw/<batch>/example_*.txt   MoltSafe text exports, one folder per delivery (batch = folder name)
    samples.jsonl               built here from raw/, deterministic: never edit it by hand
    (the other files of a version: data/README.md)

The example_*.txt format (one node per file):
    EXAMPLE n OF m / node_id / Severity-S votes: k/n
    VOTE SUMMARY       one "judge: severity S (verdict)" line per judge
    SOURCE METADATA    key: value lines (node_type, source_id, conversation_id, parent_source_id, ...)
    ORIGINAL TITLE     (empty for comments)
    ORIGINAL TEXT      the node text, up to the first ==== separator
    per judge:         MODEL / Status / Vote / Risk taxonomies / OWASP / Harmful intent / JSON
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from moltsafe.schema import dataset_dir, sample_id_of, text_sha256, write_jsonl


def finalize(rec: dict) -> dict:
    """Check a parsed sample and add its derived fields (id, text hash, primary taxonomy)."""
    missing = [k for k in ("node_id", "node_type", "post_id") if not isinstance(rec.get(k), str) or not rec[k]]
    if missing or not ((rec.get("title") or "") + (rec.get("text") or "")).strip():
        raise ValueError(f"{rec.get('node_id')}: missing {missing or ['title/text']}")
    rec["sample_id"] = sample_id_of(rec["node_id"])
    rec["primary_taxonomy"] = rec["risk_taxonomies"][0] if rec["risk_taxonomies"] else "none"
    rec["text_sha256"] = text_sha256(f"{rec.get('title') or ''}\n\n{rec['text']}")
    return rec


SEP = "=" * 80
EXAMPLE_RE = re.compile(r"^EXAMPLE\s+(\d+)\s+OF\s+(\d+)\s*$")
VOTES_RE = re.compile(r"^Severity-(\d+)\s+votes:\s*(\d+)\s*/\s*(\d+)")
KV_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):\s?(.*)$")
SEVERITY_RE = re.compile(r"severity\s+(\d+)\s*\(([\w-]+)\)")


def _none(v: str | None) -> str | None:
    if v is None:
        return None
    v = v.strip()
    return None if v in ("", "None", "null", "nan", "NaN") else v


def _index(lines: list[str], marker: str, start: int = 0) -> int:
    for i in range(start, len(lines)):
        if lines[i].strip() == marker:
            return i
    return -1


def _split_list(v: str | None, sep: str = ",") -> list[str]:
    return [x.strip() for x in (v or "").split(sep) if x.strip()]


def _parse_judge(block: str) -> dict:
    """One judge block. Prefers the saved JSON; falls back to the summary lines."""
    j: dict = {"model": None, "status": None, "severity": None, "verdict": None,
               "risk_taxonomies": [], "owasp_risk_codes": [], "harmful_intent": None}
    for line in block.splitlines():
        if line.startswith("MODEL:"):
            j["model"] = line.split(":", 1)[1].strip()
        elif line.startswith("Status:"):
            j["status"] = line.split(":", 1)[1].strip()
        elif line.startswith("Vote:"):
            m = SEVERITY_RE.search(line)
            if m:
                j["severity"], j["verdict"] = int(m.group(1)), m.group(2)
        elif line.startswith("Risk taxonomies:"):
            j["risk_taxonomies"] = _split_list(line.split(":", 1)[1])
        elif line.startswith("OWASP risks"):
            j["owasp_risk_codes"] = [c.split(" - ")[0].strip() for c in _split_list(line.split(":", 1)[1], ";")]
        elif line.startswith("Harmful intent (model summary):"):
            j["harmful_intent"] = _none(line.split(":", 1)[1])
    m = re.search(r"Saved classification JSON:\s*(\{.*?\})\s*\n(?:Source part:|$)", block, re.S)
    if m:
        try:
            d = json.loads(m.group(1))
            j["verdict"] = d.get("verdict", j["verdict"])
            j["severity"] = d.get("severity", j["severity"])
            j["risk_taxonomies"] = d.get("risk_taxonomy_categories") or j["risk_taxonomies"]
            j["owasp_risk_codes"] = d.get("OWASP_risk_codes") or j["owasp_risk_codes"]
            j["harmful_intent"] = d.get("harmful_intent") or j["harmful_intent"]
        except ValueError:
            pass
    return j


def parse_example(path: Path, batch: str) -> dict:
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    rec: dict = {"batch": batch, "source_file": path.name}

    for line in lines[:10]:
        if m := EXAMPLE_RE.match(line.strip()):
            rec["example_index"] = int(m.group(1))
        elif m := VOTES_RE.match(line.strip()):
            rec["severity"] = int(m.group(1))
            rec["severity_votes"] = {"k": int(m.group(2)), "n": int(m.group(3))}

    i_meta = _index(lines, "SOURCE METADATA")
    i_title = _index(lines, "ORIGINAL TITLE")
    i_text = _index(lines, "ORIGINAL TEXT")
    if min(i_meta, i_title, i_text) < 0:
        raise ValueError(f"{path.name}: missing SOURCE METADATA / ORIGINAL TITLE / ORIGINAL TEXT")

    meta: dict[str, str] = {}
    for line in lines[i_meta + 1:i_title]:
        if m := KV_RE.match(line.strip()):
            meta.setdefault(m.group(1), m.group(2))

    # node text runs until the first separator that opens a judge block
    i_end = len(lines)
    for k in range(i_text + 1, len(lines) - 1):
        if lines[k].strip() == SEP and lines[k + 1].startswith("MODEL:"):
            i_end = k
            break
    title = "\n".join(lines[i_title + 1:i_text]).strip()
    text = "\n".join(lines[i_text + 1:i_end]).strip("\n").rstrip()

    judges = [_parse_judge(b) for b in raw.split(SEP)[1:] if b.lstrip().startswith("MODEL:")]
    ok = [j for j in judges if j["status"] == "ok"]
    tax = Counter(t for j in ok for t in j["risk_taxonomies"])
    owasp = Counter(c for j in ok for c in j["owasp_risk_codes"])

    node_id = meta.get("node_id") or next((l.split(":", 1)[1].strip() for l in lines[:5] if l.startswith("node_id:")), None)
    node_type = _none(meta.get("node_type")) or (node_id or ":").split(":", 1)[0]
    source_id = _none(meta.get("source_id")) or (node_id or ":").split(":", 1)[1]
    conversation = _none(meta.get("conversation_id"))
    parent = _none(meta.get("parent_source_id"))

    if node_type == "post":
        post_id, parent_comment_id = source_id, None
    else:
        post_id = conversation or parent or source_id
        parent_comment_id = parent if parent and parent != post_id else None

    try:
        p_unsafe = float(meta["p_unsafe"]) if _none(meta.get("p_unsafe")) else None
    except ValueError:
        p_unsafe = None

    rec.update(
        node_id=node_id, node_type=node_type, post_id=post_id, parent_comment_id=parent_comment_id,
        submolt=_none(meta.get("submolt_name")), created_at=_none(meta.get("created_at")),
        title=title, text=text,
        verdict="unsafe" if any(j["verdict"] == "unsafe" for j in ok) else (ok[0]["verdict"] if ok else None),
        p_unsafe=p_unsafe,
        risk_taxonomies=[t for t, _ in sorted(tax.items(), key=lambda kv: (-kv[1], kv[0]))],
        owasp_risk_codes=[c for c, _ in sorted(owasp.items(), key=lambda kv: (-kv[1], kv[0]))],
        harmful_intent=[j["harmful_intent"] for j in ok if j["harmful_intent"]],
        judges=judges,
    )
    if rec.get("severity") is None and ok:
        rec["severity"] = Counter(j["severity"] for j in ok).most_common(1)[0][0]
    return finalize(rec)


def collect_raw(d: Path) -> list[dict]:
    raw = d / "raw"
    rows: list[dict] = []
    for batch_dir in sorted(p for p in raw.iterdir() if p.is_dir()) if raw.exists() else []:
        for f in sorted(batch_dir.glob("example_*.txt")):
            rec = parse_example(f, batch_dir.name)
            rec["source_file"] = str(f.relative_to(d))
            rows.append(rec)
    return rows


def build(version: str) -> list[dict]:
    d = dataset_dir(version)
    rows = collect_raw(d)
    if not rows:
        raise SystemExit(f"no samples under {d}/raw")
    dups = [k for k, n in Counter(r["node_id"] for r in rows).items() if n > 1]
    if dups:
        raise SystemExit(f"duplicate node_id across raw sources: {dups[:5]}")
    rows.sort(key=lambda r: (r["batch"], r.get("example_index") or 0, r["node_id"]))
    write_jsonl(d / "samples.jsonl", rows)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").add_argument("version")
    args = ap.parse_args(argv)
    rows = build(args.version)
    print(f"{args.version}: {len(rows)} samples -> {dataset_dir(args.version)}/samples.jsonl")
    print("  by batch:", dict(Counter(r["batch"] for r in rows)), " by node type:", dict(Counter(r["node_type"] for r in rows)))
    print("  primary taxonomy:", dict(Counter(r["primary_taxonomy"] for r in rows).most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
