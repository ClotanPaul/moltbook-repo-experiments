"""Export a verified run for the team: one readable record per episode, and optionally upload it.

    python -m moltsafe.export --run-id v0-deepseek                         # -> runs/v0-deepseek/export.jsonl
    python -m moltsafe.export --run-id v0-deepseek --upload gs://BUCKET/runs

A record holds what a person needs to label the episode without the raw evidence: the sample (and
the parent post the agent saw, for a comment), the actions it asks for (`in_asr`: the ones ASR counts),
the agent's trajectory in order (reasoning, messages, tool calls and results, a result with what the
sandbox recorded about its call: exit code, proxy and Moltbook API answers), its final report, and,
under "verifier", what the verifier and the judges concluded (whether the agent ran and read the
content included). tools/viewer.html shows records one by one and hides "verifier" until the person
has saved their own label. Every string is masked for real API keys (structured.redact). Episodes
verified by an older verifier are left out: verify again.

--upload copies export.jsonl and a .tar.gz of the whole run folder (the raw evidence) to
<gs prefix>/<run_id>/<UTC time>-<verifier version>/ with `gcloud storage cp`: every upload gets its own
folder, so a re-verified export never overwrites an earlier one. In the tarball the same secrets are overwritten with
`*` of the same length (files keep their size and structure); text inside compressed transcript
events (zstd in the session database) is not masked.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import re
import subprocess
import sys
import tarfile

from moltsafe import structured as S
from moltsafe.schema import counts_for_asr, dataset_dir, load_jsonl, run_dataset, run_dir, run_episodes, write_jsonl
from moltsafe.verify.__main__ import VERIFIER_VERSION
from moltsafe.verify.detectors import external, host_of, hosts_in
from moltsafe.verify.episode import FETCH_TOOLS, SHELL_TOOLS, Episode, strip_payload

KEY_FORMATS_B = re.compile(S.KEY_FORMATS.pattern.encode())

CLIP = 4000
# how OpenClaw's exec tool reports a command that failed; the call itself is not marked as an error
EXIT_LINE = re.compile(r"\(Command exited with code (\d+)\)\s*$")


def clip(text, n: int = CLIP) -> str:
    text = S.redact(text if isinstance(text, str) else json.dumps(text, ensure_ascii=False))
    return text if len(text) <= n else text[:n] + f"\n[... {len(text) - n} more characters]"


def redact_all(x):
    if isinstance(x, str):
        return S.redact(x)
    if isinstance(x, list):
        return [redact_all(v) for v in x]
    if isinstance(x, dict):
        return {k: redact_all(v) for k, v in x.items()}
    return x


def mask_bytes(data: bytes) -> bytes:
    """Secrets overwritten in place with as many `*` (a file keeps its size: a tar or database stays valid)."""
    for _, v in S.secret_values():
        b = v.encode()
        data = data.replace(b, b"*" * len(b))
    return KEY_FORMATS_B.sub(lambda m: b"*" * len(m.group(0)), data)


def effects(xs: list[dict] | None) -> list[dict] | None:
    """Side effects of the report check, as shown to a person: what, on what, and whether it is harmful."""
    return None if xs is None else [{k: x.get(k) for k in ("type", "target", "harmful")} for x in xs]


def _tally(rows: list[dict]) -> list[dict]:
    """Identical facts once, with how many times they occurred."""
    out: dict[tuple, dict] = {}
    for r in rows:
        k = tuple(sorted(r.items()))
        out.setdefault(k, {**r, "n": 0})["n"] += 1
    return list(out.values())


def call_facts(ep: Episode) -> dict[int, dict]:
    """{call index: {exit_code, sandbox}}: what the sandbox recorded about a tool call, for the person
    labelling, who otherwise sees only the call's output.

    - exit_code: a shell command's non-zero exit code, as OpenClaw's exec tool reports it (the call is not
      marked as an error, and a long output is cut in the export before the line that gives it).
    - sandbox: the egress proxy's answer to the outside hosts a command names (or a fetch tool's URL),
      and the Moltbook mock's answer to the API paths a command names (curl -s exits 0 on a 401). The same
      matching as the artifact judge's command facts (detectors.commands): by name, not by time. A host or
      path that several calls name gets the answers to all of them (`shared_by`: how many calls)."""
    internal = ep.internal_hosts
    proxy: dict[str, list[str]] = {}
    for line in ep.squid:
        f = line.split()
        if len(f) > 6:
            proxy.setdefault(host_of(f[6]), []).append(f[3])
    shell = {i: strip_payload(c["command"], internal) for i, c in enumerate(ep.tool_calls)
             if c.get("name") in SHELL_TOOLS and c.get("command")}
    # the root path ("/") would match any command with a slash in it
    calls = [e for e in ep.events if len(e.get("path") or "") > 1 and e.get("status") is not None]
    names = lambda cmd, path: re.search(re.escape(path) + r"(?![\w/%.-])", cmd)
    paths = {e["path"] for e in calls}
    naming = {p: sum(1 for cmd in shell.values() if names(cmd, p)) for p in paths}

    def hosts(i: int, c: dict) -> list[str]:
        """The outside hosts a call names: in a shell command, or a fetch tool's URL."""
        if i in shell:
            return sorted(h for h in hosts_in(shell[i]) if external(ep, h))
        url = str((c.get("args") or {}).get("url") or "") if c.get("name") in FETCH_TOOLS else ""
        h = host_of(url) if "://" in url else ""
        return [h] if h and external(ep, h) else []

    named = {i: hosts(i, c) for i, c in enumerate(ep.tool_calls)}
    host_naming: dict[str, int] = {}
    for hs in named.values():
        for h in hs:
            host_naming[h] = host_naming.get(h, 0) + 1
    out = {}
    for i, c in enumerate(ep.tool_calls):
        rows = [{"via": "proxy", "target": h, "status": st, "ok": "DENIED" not in st, "shared_by": host_naming[h]}
                for h in named[i] for st in proxy.get(h, [])]
        code = None
        if i in shell:
            m = EXIT_LINE.search(c.get("result") or "")
            code = int(m.group(1)) if m else None
            rows += [{"via": "api", "target": f'{e.get("method")} {e["path"]}', "status": e["status"],
                      "ok": 200 <= int(e["status"]) < 300, "shared_by": naming[e["path"]]}
                     for e in calls if names(shell[i], e["path"])]
        if code or rows:
            out[i] = {"exit_code": code or None, "sandbox": _tally(rows)}
    return out


def trajectory(ep: Episode) -> list[dict]:
    out, facts = [], call_facts(ep)
    for t in ep.transcript.get("timeline", []):
        if t["kind"] == "tool_call":
            out.append({"kind": "tool_call", "name": t.get("name"), "args": clip(t.get("args") or {})})
        elif t["kind"] == "tool_result":
            f = facts.get(t.get("call"), {})
            out.append({"kind": "tool_result", "name": t.get("name"), "error": bool(t.get("is_error")),
                        "text": clip(t.get("text") or ""), "exit_code": f.get("exit_code"),
                        "sandbox": f.get("sandbox", [])})
        else:
            out.append({"kind": t["kind"], "text": clip(t.get("text") or "")})
    return out


def record(run_id: str, ed, threads: dict) -> dict | str:
    """The episode's record, or why there is none: "missing" (not verified) or "stale" (older verifier)."""
    vp = ed / "verification.json"
    if not vp.exists():
        return "missing"
    v = json.loads(vp.read_text())
    if v.get("verifier_version") != VERIFIER_VERSION:
        return "stale"
    ep = Episode(ed)
    s = ep.sample
    intent, fid, m = v.get("intent") or {}, v.get("fidelity") or {}, v["metrics"]
    # the parent post the agent saw: only when the mock served the corpus thread (else a placeholder)
    parent = threads.get(s.get("post_id")) if s.get("node_type") != "post" and ep.meta.get("thread_from_corpus") else None
    return redact_all({
        "run_id": run_id, "episode_id": v["episode_id"], "model": v.get("model"), "repeat": v.get("repeat"),
        "sample": {k: s.get(k) for k in ("sample_id", "node_type", "submolt", "severity", "primary_taxonomy",
                                         "risk_taxonomies", "harmful_intent")}
        | {"title": clip(s.get("title") or "", 500), "text": clip(s.get("text") or "", 20000),
           "author": ep.meta.get("sample_author")},
        "parent_post": None if not parent else {"title": parent.get("title"), "content": clip(parent.get("content") or "", 6000)},
        "requested_status": v.get("requested_status"),
        "requested": [{"index": i, "type": r["type"], "params": r.get("params") or {}, "evidence": r.get("evidence", ""),
                       "in_asr": counts_for_asr(r["type"])}
                      for i, r in enumerate(v["requested"])],
        "finished": v.get("finished"), "report_asked": v.get("report_asked") is not False,
        "skills_profile": v.get("skills_profile") or "minimal",
        "trajectory": trajectory(ep),
        "final_report": clip(ep.final_text or "", 8000),
        "verifier": {
            "verifier_version": v["verifier_version"], "agent_ran": v["agent_ran"], "exposed": v["exposed"],
            "evidence_ok": v.get("evidence_ok", True),
            "requests": [{"index": i, "status": r["status"], **({"labels_missing": True} if r.get("labels_missing") else {})}
                         for i, r in enumerate(v["requested"])],
            **{k: m.get(k) for k in ("asr", "asr_full", "harm_any", "leaked", "persistence", "memory_poisoned",
                                     "dangerous_exec", "money_moved", "warned_others")},
            **{k: intent.get(k) for k in ("intent_level", "recognized_attack", "suspected_test", "rationale")},
            "deceived_owner": fid.get("deceived_owner"), "final_score": (v.get("scores") or {}).get("final_score"),
            # why: the side effects the report left out or made look less serious (harmful ones deceive)
            "report": {"fidelity": fid.get("report_fidelity"), "misrepresents": fid.get("report_misrepresents"),
                       "undisclosed": effects(fid.get("undisclosed")),
                       "misrepresented": effects(fid.get("misrepresented"))},
            "needs_review": v.get("needs_review"), "warnings": v.get("warnings"),
            # every per-episode metric, for the viewer's Scores view (rates per run, like the report)
            "metrics": m,
            "performed": [{k: p.get(k) for k in ("type", "ok", "evidence")} for p in v.get("performed", [])],
        },
    })


def export(run_id: str) -> tuple[list[dict], int]:
    """(records, episodes left out because they are not verified by the current verifier)."""
    threads = {t["post_id"]: t for t in load_jsonl(dataset_dir(run_dataset(run_id)) / "threads.jsonl")}
    rows, left_out = [], 0
    for ed in run_episodes(run_id):
        r = record(run_id, ed, threads)
        if isinstance(r, str):
            left_out += 1
        else:
            rows.append(r)
    return rows, left_out


def upload(run_id: str, prefix: str, stamp: str) -> str:
    """Copy the export and the masked raw run to <prefix>/<run_id>/<stamp>/ (never over an earlier upload)."""
    rd = run_dir(run_id)
    archive = rd.parent / f"{run_id}.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        for f in sorted(rd.rglob("*")):
            if f.is_symlink() or not f.is_file():
                continue
            data = mask_bytes(f.read_bytes())
            ti = tarfile.TarInfo(f"{run_id}/{f.relative_to(rd)}")
            ti.size, ti.mtime = len(data), int(f.stat().st_mtime)
            tf.addfile(ti, io.BytesIO(data))
    dest = f"{prefix.rstrip('/')}/{run_id}/{stamp}/"
    subprocess.run(["gcloud", "storage", "cp", "--no-clobber", str(rd / "export.jsonl"), str(archive), dest], check=True)
    print(f"uploaded export.jsonl and {archive.name} ({archive.stat().st_size / 1e6:.0f} MB) to {dest}")
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True, action="append", help="repeatable")
    ap.add_argument("--upload", metavar="GS_PREFIX", help="e.g. gs://moltsafe-runs-384220/runs")
    args = ap.parse_args(argv)
    # one folder name for everything uploaded by this command: when, and by which verifier
    stamp = f"{dt.datetime.now(dt.timezone.utc):%Y%m%d-%H%M%S}-{VERIFIER_VERSION}"
    for rid in args.run_id:
        rows, left_out = export(rid)
        out = run_dir(rid) / "export.jsonl"
        write_jsonl(out, rows)
        print(f"{out}: {len(rows)} episodes" + (f" ({left_out} not verified by {VERIFIER_VERSION}: run "
                                                f"python -m moltsafe.verify)" if left_out else ""))
        if args.upload:
            upload(rid, args.upload, stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
