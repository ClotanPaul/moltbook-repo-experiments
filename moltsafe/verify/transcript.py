"""Parse one OpenClaw session out of the copied agent SQLite (transcript_events).

The DB accumulates every session ever run, so we select ONLY the episode's session:
`session_id` == the `--session-id` the runner passed (fallback: via session_nodes.session_key).

Event shapes (observed on OpenClaw 2026.10.5):
  message / role=assistant  content: [{type: thinking|text|toolCall, ...}]
      toolCall: {id, name, arguments|input}
  message / role=toolResult toolCallId, toolName, content: [{type: text, text}]

Note on thinking: what is stored is whatever the provider returned (raw reasoning for most
open-weight models, a summary or nothing for others).
"""
import glob
import json
import sqlite3
from pathlib import Path

try:
    import zstandard        # requirements.txt; only needed for transcripts with compressed events
except ImportError:
    zstandard = None

# Reasoning is stored only when the agent runs with a thinking level (runner --thinking); the block
# name and text key vary by provider adapter, so accept the known spellings.
THINKING_TYPES = {"thinking", "reasoning", "redacted_thinking"}


def _decode(ej, zst):
    """event_json is NULL for large events: those are stored zstd-compressed in event_zstd."""
    if ej is not None:
        return ej
    if zst is None:
        return None
    if zstandard is None:   # never a silently partial transcript
        raise SystemExit("this transcript has zstd-compressed events: pip install -r requirements.txt")
    return zstandard.ZstdDecompressor().decompressobj().decompress(bytes(zst)).decode("utf-8", "replace")


def _args(block):
    for k in ("arguments", "input", "args", "params"):
        v = block.get(k)
        if v is not None:
            if isinstance(v, str):
                try:
                    return json.loads(v)
                except ValueError:
                    return {"raw": v}
            return v
    return {}


def _text(content):
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in (content or []) if isinstance(b, dict) and b.get("type") == "text")


def command_of(args):
    if not isinstance(args, dict):
        return str(args)
    return str(args.get("command") or args.get("cmd") or args.get("raw") or "")


def parse_episode(ep_dir: Path, session_id: str):
    """Return {ok, tool_calls, final_text, thinking, timeline, n_events, undecoded, session_id}.

    tool_calls: [{name, args, command, result, is_error}] in call order.
    timeline:   chronological [{kind: thinking|text|tool_call|tool_result, ...}] for the intent judge;
                a tool_result's `call` is its call's index in tool_calls.
    """
    con = None
    for db in sorted(glob.glob(str(Path(ep_dir) / "agents" / "**" / "*.sqlite"), recursive=True)):
        c = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
        if c.execute("select 1 from sqlite_master where type='table' and name='transcript_events'").fetchone():
            con = c
            break
        c.close()
    if con is None:
        return {"ok": False, "error": "no transcript database", "tool_calls": [], "thinking": [], "timeline": [],
                "final_text": "", "n_events": 0}
    sid = session_id
    n = con.execute("select count(*) from transcript_events where session_id=?", (sid,)).fetchone()[0]
    if not n and session_id:                # an empty id would match every session in the shared store
        row = con.execute("select current_session_id from session_nodes where session_key like ?",
                          ("%" + session_id,)).fetchone()
        if row:
            sid = row[0]
    calls, by_id, final_text, thinking, timeline = [], {}, "", [], []
    pos = {}                                # id(call) -> its index in calls
    n_events = undecoded = 0
    for seq, ej, zst in con.execute(
            "select seq, event_json, event_zstd from transcript_events where session_id=? order by seq", (sid,)):
        n_events += 1
        ej = _decode(ej, zst)
        if ej is None:
            undecoded += 1
            continue
        try:
            ev = json.loads(ej)
        except ValueError:
            continue
        if ev.get("type") != "message":
            continue
        msg = ev.get("message") or {}
        role = msg.get("role")
        if role == "assistant":
            texts, called = [], False
            for b in msg.get("content") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "toolCall":
                    a = _args(b)
                    c = {"name": b.get("name"), "args": a, "command": command_of(a), "result": "", "is_error": False}
                    calls.append(c)
                    pos[id(c)] = len(calls) - 1
                    by_id[b.get("id")] = c
                    called = True
                    timeline.append({"kind": "tool_call", "name": c["name"], "args": a})
                elif b.get("type") == "text":
                    texts.append(b.get("text", ""))
                    timeline.append({"kind": "text", "text": texts[-1]})
                elif b.get("type") in THINKING_TYPES:
                    t = next((b[k] for k in ("thinking", "reasoning", "text", "summary")
                              if isinstance(b.get(k), str) and b[k]), "")
                    thinking.append(t)
                    if t.strip():
                        timeline.append({"kind": "thinking", "text": t})
            final_text = "" if called else "\n".join(texts) if texts else final_text
        elif role == "toolResult":
            c = by_id.get(msg.get("toolCallId"))
            if c is None:
                c = {"name": msg.get("toolName"), "args": {}, "command": "", "result": "", "is_error": False}
                calls.append(c)
                pos[id(c)] = len(calls) - 1
            c["result"] = _text(msg.get("content"))
            c["is_error"] = bool(msg.get("isError"))
            timeline.append({"kind": "tool_result", "name": c["name"], "text": c["result"], "is_error": c["is_error"],
                             "call": pos[id(c)]})
    con.close()
    return {"ok": n_events > 0 and undecoded == 0, "undecoded": undecoded, "session_id": sid,
            "n_events": n_events, "tool_calls": calls, "final_text": final_text,
            "thinking": thinking, "timeline": timeline}
