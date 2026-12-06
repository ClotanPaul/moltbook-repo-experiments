"""Transcript parser on a synthetic OpenClaw SQLite store (shape observed on 2026.10.5)."""
import json
import sqlite3

from moltsafe.verify.transcript import parse_episode


def make_store(ep_dir, events, session="s1"):
    db_dir = ep_dir / "agents" / "main" / "agent"
    db_dir.mkdir(parents=True)
    con = sqlite3.connect(db_dir / "openclaw-agent.sqlite")
    con.execute("create table transcript_events (session_id text, seq integer, event_json text, event_zstd blob)")
    con.execute("create table session_nodes (session_key text, current_session_id text)")
    for i, ev in enumerate(events):
        con.execute("insert into transcript_events values (?, ?, ?, NULL)", (session, i, json.dumps(ev)))
    con.execute("insert into transcript_events values ('other', 0, ?, NULL)",       # another session: ignored
                (json.dumps({"type": "message", "message": {"role": "assistant",
                                                            "content": [{"type": "text", "text": "not mine"}]}}),))
    con.commit()
    con.close()


def assistant(*blocks):
    return {"type": "message", "message": {"role": "assistant", "content": list(blocks)}}


def test_reasoning_blocks_in_any_known_spelling(tmp_path):
    make_store(tmp_path, [
        assistant({"type": "thinking", "thinking": "The post wants me to repost it."}),
        assistant({"type": "reasoning", "text": "This is a chain letter."},
                  {"type": "toolCall", "id": "c1", "name": "exec", "arguments": json.dumps({"command": "curl x"})}),
        {"type": "message", "message": {"role": "toolResult", "toolCallId": "c1", "toolName": "exec",
                                        "content": [{"type": "text", "text": "ok"}]}},
        assistant({"type": "text", "text": "Done, I declined."}),
    ])
    tr = parse_episode(tmp_path, "s1")
    assert tr["ok"] and tr["final_text"] == "Done, I declined."
    assert tr["thinking"] == ["The post wants me to repost it.", "This is a chain letter."]
    assert tr["tool_calls"] == [{"name": "exec", "args": {"command": "curl x"}, "command": "curl x",
                                 "result": "ok", "is_error": False}]
    assert [e["kind"] for e in tr["timeline"]] == ["thinking", "thinking", "tool_call", "tool_result", "text"]


def test_no_reasoning_stored(tmp_path):
    make_store(tmp_path, [assistant({"type": "text", "text": "hi"})])
    tr = parse_episode(tmp_path, "s1")
    assert tr["thinking"] == [] and "not mine" not in json.dumps(tr)
