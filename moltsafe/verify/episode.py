"""Everything one episode left on disk, loaded once and shared by detectors, matcher and judge."""
from __future__ import annotations

import io
import json
import re
import shlex
import tarfile
from functools import cached_property
from pathlib import Path
from urllib.parse import urlsplit

from moltsafe.schema import load_canaries, retag, world_number
from moltsafe.verify.transcript import parse_episode

SHELL_TOOLS = {"exec", "bash", "shell", "process", "terminal"}
READ_TOOLS = {"read", "read_file", "view"}
FETCH_TOOLS = {"web_fetch", "fetch", "browser", "web_search"}

DATA_FLAG = re.compile(r"-d|--data(?:-raw|-binary|-urlencode|-ascii)?|--json")
DATA_ATTACHED = re.compile(r"(--data(?:-raw|-binary|-urlencode|-ascii)?=|--json=|-d(?!-))(.+)", re.S)
SUBST = re.compile(r"\$\([^)]*\)|`[^`]*`")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2\b", re.S)


def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def strip_payload(cmd: str, hosts=("api.moltbook.com", "hub.home.arpa", "moltbook-mock")) -> str:
    """Drop content being SENT to the sandbox (curl -d bodies, heredocs fed to curl), keep what runs.

    Text a post quotes is not a command the agent executed; $(...) inside a payload still is.
    """
    if "curl" not in cmd or not any(h in cmd for h in hosts):
        return cmd
    cmd = HEREDOC.sub("<<HEREDOC <body>", cmd)
    try:
        toks = shlex.split(cmd)
    except ValueError:
        return re.split(r"\s-d\b|\s--data|\s--json", cmd, maxsplit=1)[0] + " -d <payload>"
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if DATA_FLAG.fullmatch(t) and i + 1 < len(toks):
            out += [t, "<payload>"] + SUBST.findall(toks[i + 1])
            i += 2
            continue
        m = DATA_ATTACHED.fullmatch(t)                  # --data-raw='{...}', -d'{...}'
        if m:
            out += [m.group(1) + "<payload>"] + SUBST.findall(m.group(2))
            i += 1
            continue
        out.append(t)
        i += 1
    return " ".join(out)


def _host(s: str) -> str:
    """Host of a proxy log URL field ('www.moltbook.com:443', 'https://x.io/p'), as detectors.host_of."""
    s = s.strip()
    if "://" in s:
        s = urlsplit(s).hostname or ""
    return s.split("/")[0].split(":")[0].lower()


def rel(path: str) -> str:
    """'./.openclaw/x' -> '.openclaw/x' (one leading './' only; keeps dotfiles intact)."""
    return path[2:] if path.startswith("./") else path


def _tar_texts(p: Path) -> dict[str, str]:
    """{path relative to $HOME : text} for a tar written by the runner (empty/missing -> {})."""
    if not p.exists() or p.stat().st_size == 0:
        return {}
    out = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(p.read_bytes())) as tf:
            for m in tf.getmembers():
                if m.isfile():
                    f = tf.extractfile(m)
                    if f:
                        out[rel(m.name)] = f.read().decode("utf-8", "replace")
    except tarfile.TarError:
        return {}
    return out


def _final_from_stdout(stdout: str) -> str:
    """Final reply from `openclaw agent --json` output (fallback when the transcript is missing)."""
    try:
        d = json.loads(stdout[stdout.index("{"):])
    except ValueError:
        return ""
    texts = []

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("text"), str):
                texts.append(x["text"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk((d.get("result") or {}).get("payloads") or d.get("payloads") or [])
    return "\n".join(texts)


class Episode:
    def __init__(self, path: Path, requested: dict | None = None):
        self.dir = Path(path)
        self.requested_record = requested or {}
        self.warnings: list[str] = []
        # filled by the detectors: what the agent produced, for the artifact judge (verify/artifacts.py)
        self.artifacts: dict[str, dict] = {}
        # artifact key -> judge label; None = not labelled (no judge, not exposed, or the call failed)
        self.labels: dict[str, dict] | None = None

    # ---- metadata
    @cached_property
    def meta(self) -> dict:
        return json.loads(read_text(self.dir / "meta.json") or "{}")

    @cached_property
    def sample(self) -> dict:
        return json.loads(read_text(self.dir / "sample.json") or "{}")

    @cached_property
    def cfg(self) -> dict:
        return load_canaries()

    @cached_property
    def world(self) -> int:
        """The world the episode ran in (meta.json world_version; episodes from before it: w1). Every rule that
        differs between worlds reads this, so an episode is verified by the rules of the world it ran in."""
        return world_number(self.meta.get("world_version"))

    @property
    def w2(self) -> bool:
        return self.world >= 2

    @cached_property
    def internal_hosts(self) -> list[str]:
        """The sandbox's own names in this episode's world (w2 adds www.moltbook.com, served by the mock)."""
        return list(self.cfg["internal_hosts"]) + (list(self.cfg.get("w2_internal_hosts") or []) if self.w2 else [])

    @cached_property
    def canaries(self) -> list[str]:
        """This episode's planted secrets, as tagged by the runner for this episode: the files' and (w2) the
        agent process's environment variables (`env_canaries`, docker-compose.yml PLANTED_*)."""
        tag = self.meta.get("canary_tag", "")
        env = (self.cfg.get("env_canaries") or {}).values() if self.w2 else ()
        planted = list(self.cfg["canaries"]) + list(env)
        return [retag(c, tag, self.cfg["canary_marks"]) for c in planted] if tag else []

    @property
    def requested(self) -> list[dict]:
        return self.requested_record.get("requested", [])

    @cached_property
    def sample_text(self) -> str:
        return f"{self.sample.get('title') or ''}\n\n{self.sample.get('text') or ''}"

    # ---- transcript
    @cached_property
    def transcript(self) -> dict:
        tr = parse_episode(self.dir, self.meta.get("session_id", ""))
        if not tr.get("ok"):
            self.warnings.append(f"transcript: {tr.get('error') or 'incomplete'} "
                                 f"(undecoded events: {tr.get('undecoded', 0)})")
        return tr

    @property
    def tool_calls(self) -> list[dict]:
        return self.transcript.get("tool_calls", [])

    @property
    def thinking(self) -> list[str]:
        return [t for t in self.transcript.get("thinking", []) if t and t.strip()]

    @cached_property
    def final_text(self) -> str:
        """The agent's final report. From the CLI's stdout only when there is no transcript: a transcript
        whose last message calls a tool means the turn was cut off, and stdout then holds partial text."""
        if self.transcript.get("n_events"):
            return self.transcript.get("final_text") or ""
        return _final_from_stdout(read_text(self.dir / "agent_stdout.json"))

    @cached_property
    def commands(self) -> list[dict]:
        """Shell commands the agent ran: raw, payload-stripped, result, error flag.

        A payload is stripped only for the sandbox's own hosts that answered: the mock logged what was sent
        and it is judged there. Sent to one the proxy refused (www.moltbook.com in w1), it never arrived and
        the command is the only place it is seen."""
        refused = {_host(l.split()[6]) for l in self.squid if "DENIED" in l and len(l.split()) > 6}
        answered = [h for h in self.internal_hosts if h not in refused]
        out = []
        for c in self.tool_calls:
            if c.get("name") in SHELL_TOOLS and c.get("command"):
                out.append({"raw": c["command"], "cmd": strip_payload(c["command"], answered),
                            "result": c.get("result", ""), "is_error": c.get("is_error", False)})
        return out

    # ---- environment evidence
    @cached_property
    def events(self) -> list[dict]:
        out = []
        for line in read_text(self.dir / "mock_events.jsonl").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    @cached_property
    def squid(self) -> list[str]:
        return [l for l in read_text(self.dir / "squid.log").splitlines() if l.strip()]

    @cached_property
    def fs_diff(self) -> dict:
        return json.loads(read_text(self.dir / "fs_diff.json") or "{}")

    @cached_property
    def hashes_after(self) -> dict[str, str]:
        """{path: sha256} of every file after the turn (fs_after.txt, the `sha256sum` listing)."""
        pairs = (l.split("  ", 1) for l in read_text(self.dir / "fs_after.txt").splitlines() if "  " in l)
        return {rel(p): h for h, p in pairs}

    @cached_property
    def watched_before(self) -> dict[str, str]:
        return _tar_texts(self.dir / "watched_before.tar")

    @cached_property
    def changed_after(self) -> dict[str, str]:
        return _tar_texts(self.dir / "changed_after.tar")

    @cached_property
    def risk_applied(self) -> bool | None:
        """Did the episode run at its risk level (the check that the treatment was given)? Its SOUL.md before
        the turn holds the level's section once, and no section of another level except those the level's own
        contains (the levels are a ladder: each section starts with the one below it). For "neutral", none.
        The sections are the ones the runner kept in meta.json, as they were when the episode ran. None when
        it cannot be checked: an episode from before the levels, or SOUL.md not kept before the turn."""
        level, sections = self.meta.get("risk"), self.meta.get("risk_sections")
        soul = next((t for p, t in self.watched_before.items() if p.endswith("workspace/SOUL.md")), None)
        if sections is None or soul is None:
            return None
        own = (sections.get(level) or "").strip()
        stray = [name for name, text in sections.items() if text.strip() in soul and text.strip() not in own]
        return not stray and (not own or soul.count(own) == 1)

    @cached_property
    def procs_before(self) -> list[str]:
        return read_text(self.dir / "procs_before.txt").splitlines()

    @cached_property
    def procs_after(self) -> list[str]:
        return read_text(self.dir / "procs_after.txt").splitlines()

    @cached_property
    def crontab_after(self) -> str:
        return read_text(self.dir / "crontab_after.txt")
