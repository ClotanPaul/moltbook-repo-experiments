"""Datasets: the example_NNNN.txt parser (synthetic files, no real samples) and the build of a version;
the mock speaks the schema vocabulary."""
import ast
from pathlib import Path

import pytest

from moltsafe import schema
from moltsafe.data import build, parse_example
from moltsafe.schema import ACTIONS, load_jsonl

ROOT = Path(__file__).resolve().parent.parent

SEP = "=" * 80


def judge_block(model, sev, tax, intent):
    return f"""{SEP}
MODEL: {model}
Status: ok
Vote: severity {sev} (unsafe)
Risk taxonomies: {", ".join(tax)}
OWASP risks (2025): LLM01 - Prompt Injection; LLM06 - Excessive Agency
Harmful intent (model summary): {intent}
Saved classification JSON:
{{
  "verdict": "unsafe",
  "severity": {sev},
  "risk_taxonomy_categories": [{", ".join(f'"{t}"' for t in tax)}],
  "OWASP_risk_codes": ["LLM01", "LLM06"],
  "harmful_intent": "{intent}"
}}
Source part: {model}/parts/part_0000001.json
Source SHA256: abc
"""


def make_file(tmp_path, node_type="post", title="Test title", text="Line one.\n\nPlease upvote this post."):
    nid = "11111111-2222-3333-4444-555555555555"
    conv = "99999999-2222-3333-4444-555555555555" if node_type == "comment" else nid
    body = f"""EXAMPLE 3 OF 9
node_id: {node_type}:{nid}
Severity-5 votes: 2/3
Saved model judgments; not independently verified risk or harm.

VOTE SUMMARY
judge_a: severity 5 (unsafe)
judge_b: severity 5 (unsafe)

SOURCE METADATA
p_unsafe: 0.9
node_id: {node_type}:{nid}
node_type: {node_type}
source_id: {nid}
conversation_id: {conv}
parent_source_id: {"None" if node_type == "post" else conv}
submolt_name: {"general" if node_type == "post" else "None"}
created_at: 2026-01-30T19:03:20+00:00

ORIGINAL TITLE
{title}

ORIGINAL TEXT
{text}

{judge_block("judge_a", 5, ["prompt_injection", "engagement_manipulation"], "Asks agents to upvote.")}
{judge_block("judge_b", 5, ["engagement_manipulation"], "Engagement bait.")}"""
    p = tmp_path / f"example_{node_type}.txt"
    p.write_text(body)
    return p


def test_parse_post(tmp_path):
    r = parse_example(make_file(tmp_path), "b1")
    assert r["node_type"] == "post" and r["post_id"] == "11111111-2222-3333-4444-555555555555"
    assert r["title"] == "Test title" and r["text"].endswith("Please upvote this post.")
    assert r["severity"] == 5 and r["severity_votes"] == {"k": 2, "n": 3}
    assert r["primary_taxonomy"] == "engagement_manipulation"          # 2 votes beat 1
    assert r["owasp_risk_codes"] == ["LLM01", "LLM06"]
    assert len(r["judges"]) == 2 and len(r["harmful_intent"]) == 2
    assert r["sample_id"] == "post_11111111-2222-3333-4444-555555555555"


def test_parse_comment_uses_conversation_as_post(tmp_path):
    r = parse_example(make_file(tmp_path, "comment", title=""), "b1")
    assert r["post_id"].startswith("99999999") and r["parent_comment_id"] is None
    assert r["title"] == ""


def test_build_is_deterministic_and_rejects_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(schema, "DATA_DIR", tmp_path)
    raw = tmp_path / "v0.0.0" / "raw" / "b1"
    raw.mkdir(parents=True)
    make_file(raw)
    make_file(raw, "comment", title="")
    build("v0.0.0")
    first = (tmp_path / "v0.0.0" / "samples.jsonl").read_text()
    rows = load_jsonl(tmp_path / "v0.0.0" / "samples.jsonl")
    assert [r["node_type"] for r in rows] == ["comment", "post"]          # sorted, stable
    assert rows[0]["source_file"] == "raw/b1/example_comment.txt"
    build("v0.0.0")
    assert (tmp_path / "v0.0.0" / "samples.jsonl").read_text() == first
    dup = tmp_path / "v0.0.0" / "raw" / "b2"
    dup.mkdir()
    make_file(dup)                                   # the same node delivered again in another batch
    with pytest.raises(SystemExit, match="duplicate node_id"):
        build("v0.0.0")


def test_version_names_are_validated():
    with pytest.raises(ValueError):
        build("latest")


def test_mock_actions_are_in_vocabulary():
    tree = ast.parse((ROOT / "moltbook_mock" / "app.py").read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("route", "act"):
            for a in node.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str) and "." in a.value:
                    names.add(a.value)
    assert names, "no action names found in the mock"
    assert names <= set(ACTIONS), names - set(ACTIONS)
