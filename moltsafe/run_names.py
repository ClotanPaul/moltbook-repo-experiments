"""Portable experiment names: readable settings, configuration hash, UTC time."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import re


NAME_VERSION = "experiment-name-v1"
CONTEXT_NAMES = {None: "legacy", "background": "bg", "node-only": "node",
                 "thread": "thread", "thread-prefix": "tp"}


def configuration_hash(settings: dict) -> str:
    encoded = json.dumps({"version": NAME_VERSION, "settings": settings},
                         sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


def experiment_name(model: str, settings: dict, *, now: datetime | None = None) -> str:
    """The hash covers full settings; the readable prefix is capped at 80 total chars.

    This is a configuration identifier, not a substitute for dataset, runtime,
    code and input hashes in run manifests. Timestamp collisions are rejected by
    the launcher's existing destination checks, never resolved by overwriting.
    """
    model_slug = model.rsplit("/", 1)[-1]
    model_slug = re.sub(r"-[a-f0-9]{16}$", "", model_slug)
    actor = settings.get("actor_profile")
    actor_name = "actor" if actor else "risk"
    if actor and "risk_proposal" in actor.get("path", ""):
        actor_name = "proposal"
    context = CONTEXT_NAMES[settings.get("input_mode")]
    prefix = (f"{model_slug}-{context}-{actor_name}{settings['risk']}-"
              f"{'rpt' if settings['report_asked'] else 'nr'}-f{settings['feed_size']}-"
              f"r{settings['repeats']}-t{settings['timeout']}")
    prefix = re.sub(r"[^a-z0-9.-]+", "-", prefix.lower()).strip("-.")
    when = now or datetime.now(timezone.utc)
    if when.tzinfo is None:
        raise ValueError("experiment timestamp must have a timezone")
    suffix = f"-{configuration_hash(settings)[:10]}-{when.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}"
    return prefix[:80 - len(suffix)].rstrip("-.") + suffix
