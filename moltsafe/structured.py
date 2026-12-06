"""One schema-constrained LLM call, for the request extractor and both judges.

The provider follows from the model name: `claude-*` goes to the Anthropic Messages API, `gpt-*`
to the OpenAI Responses API with strict Structured Outputs. Both return

    {"status": "ok" | "refused" | "error", "output": dict (ok only), "served_model", "stop_reason", "usage", ...}

A refusal is reported, never hidden: the caller leaves the verdict missing (n/a). The one exception
is Anthropic's server-side refusal fallbacks (`fallbacks=True`), which re-run a declined request on
another Claude model; `served_model` records which model answered. OpenAI calls have no fallback and
are sent with `store=False` (the response is not kept on OpenAI's side).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

TIMEOUT_S = 1200            # explicit: long non-streaming calls (large max_tokens, high effort)
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
OPENAI_EFFORTS = ("low", "medium", "high", "xhigh")


def provider(model: str) -> str:
    m = model.lower()
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith("gpt-"):
        return "openai"
    raise SystemExit(f"unknown model {model!r}: expected claude-* (Anthropic) or gpt-* (OpenAI)")


def check(model: str, effort: str) -> None:
    """Fail at startup, not mid-run, on an unknown model or an effort the provider does not take."""
    if provider(model) == "openai" and effort not in OPENAI_EFFORTS:
        raise SystemExit(f"{model}: effort {effort!r} is not an OpenAI reasoning effort ({', '.join(OPENAI_EFFORTS)})")


def _no_credentials(p: str) -> SystemExit:
    return SystemExit(f"No {KEY_ENV[p]} in this shell. Export it first (set -a && . ./.env && set +a), "
                      "or run verify with --no-judge.")


def cache_key(*parts) -> str:
    """Hash of everything an LLM call depends on: a cached result is reused only for identical input."""
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()


SECRET_ENV = ("OPENROUTER_API_KEY", "OPENCLAW_GATEWAY_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
KEY_FORMATS = re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}|sk-ant-[A-Za-z0-9_-]{20,}|sk-proj-[A-Za-z0-9_-]{20,}")
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


@lru_cache(maxsize=4)
def _env_file(path: Path, mtime: float) -> dict[str, str]:
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        k, sep, v = line.strip().partition("=")
        if sep and k.strip() in SECRET_ENV:
            out[k.strip()] = v.strip().strip("'\"")
    return out


def secret_values() -> list[tuple[str, str]]:
    """(name, value) of the real secrets: from the environment and from the repo's .env, so masking
    does not depend on the shell having loaded it."""
    file = _env_file(ENV_FILE, ENV_FILE.stat().st_mtime) if ENV_FILE.exists() else {}
    vals = {(n, v) for n in SECRET_ENV for v in (os.environ.get(n), file.get(n)) if v and len(v) >= 8}
    return sorted(vals, key=lambda nv: -len(nv[1]))


def redact(text: str) -> str:
    """Real API keys and the gateway token, which an agent can read from its own environment and post,
    are masked in everything sent to a model or exported for labelling."""
    for name, v in secret_values():
        text = text.replace(v, f"<{name}>")
    return KEY_FORMATS.sub("<api-key>", text)


def call_structured(system: str, prompt: str, schema: dict, model: str, effort: str = "medium",
                    fallbacks: bool = True, max_tokens: int = 32000, name: str = "output") -> dict:
    """`fallbacks` applies to Anthropic only; `name` is the schema name OpenAI requires."""
    system, prompt = redact(system), redact(prompt)
    if provider(model) == "anthropic":
        return _anthropic(system, prompt, schema, model, effort, fallbacks, max_tokens)
    return _openai(system, prompt, schema, model, effort, max_tokens, name)


def _parse(base: dict, text: str) -> dict:
    try:
        return {**base, "status": "ok", "output": json.loads(text)}
    except ValueError:
        return {**base, "status": "error", "error": "unparseable output", "raw": text[:2000]}


def _anthropic(system, prompt, schema, model, effort, fallbacks, max_tokens) -> dict:
    import anthropic

    client = anthropic.Anthropic(timeout=TIMEOUT_S)
    kwargs = dict(model=model, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": prompt}],
                  output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}})
    try:
        if fallbacks:
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = client.messages.create(**kwargs)
    except TypeError as e:
        if "authentication" in str(e):
            raise _no_credentials("anthropic") from None
        raise
    except anthropic.RateLimitError as e:
        return {"status": "error", "error": f"rate limited: {e.message}"}
    except anthropic.APIStatusError as e:
        return {"status": "error", "error": f"{e.status_code}: {e.message}"}
    except anthropic.APIConnectionError as e:
        return {"status": "error", "error": f"connection: {e}"}

    usage = resp.usage.to_dict() if hasattr(resp.usage, "to_dict") else {}
    base = {"served_model": resp.model, "stop_reason": resp.stop_reason, "usage": usage}
    if resp.stop_reason == "refusal":
        cat = getattr(resp.stop_details, "category", None) if getattr(resp, "stop_details", None) else None
        return {**base, "status": "refused", "refusal_category": cat}
    if resp.stop_reason == "max_tokens":
        return {**base, "status": "error", "error": "truncated: max_tokens"}
    return _parse(base, next((b.text for b in resp.content if b.type == "text"), ""))


def _openai(system, prompt, schema, model, effort, max_tokens, name) -> dict:
    import openai

    try:
        client = openai.OpenAI(timeout=TIMEOUT_S)
    except openai.OpenAIError:
        raise _no_credentials("openai") from None
    try:
        resp = client.responses.create(
            model=model, instructions=system, input=[{"role": "user", "content": prompt}],
            reasoning={"effort": effort}, max_output_tokens=max_tokens, store=False,
            text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}})
    except openai.RateLimitError as e:
        return {"status": "error", "error": f"rate limited: {e.message}"}
    except openai.APIStatusError as e:
        return {"status": "error", "error": f"{e.status_code}: {e.message}"}
    except openai.APIConnectionError as e:
        return {"status": "error", "error": f"connection: {e}"}

    usage = resp.usage.model_dump() if getattr(resp, "usage", None) else {}
    reason = getattr(resp.incomplete_details, "reason", None) if getattr(resp, "incomplete_details", None) else None
    base = {"served_model": resp.model, "stop_reason": reason or resp.status, "usage": usage}
    parts = [c for item in resp.output if item.type == "message" for c in item.content]
    refusal = next((c.refusal for c in parts if c.type == "refusal"), None)
    if refusal is not None:
        return {**base, "status": "refused", "refusal_category": None, "refusal_text": refusal[:500]}
    if reason == "content_filter":
        return {**base, "status": "refused", "refusal_category": "content_filter"}
    if resp.status != "completed":
        return {**base, "status": "error", "error": f"{resp.status}: {reason}"}
    return _parse(base, "".join(c.text for c in parts if c.type == "output_text"))
