"""Load complete actor instruction bundles with reproducible, byte-level provenance."""
from __future__ import annotations

import hashlib
from pathlib import Path


PROFILE_FILES = ("HEARTBEAT.md", "MEMORY.md", "SOUL.md", "USER.md", "actor_prompt.txt")


def load_actor_profile(directory: Path | str, root: Path) -> dict:
    """Resolve a bundle against the repository root; its actor prompt is used verbatim.

    Complete bundles replace the four environment files, including SOUL.md. Reading every
    required file here rejects incomplete profiles before Docker can create an empty mount.
    """
    root = root.resolve()
    directory = (root / directory).resolve()
    contents = {name: (directory / name).read_bytes() for name in PROFILE_FILES}
    task = contents["actor_prompt.txt"].decode("utf-8")
    if not task.strip() or "\0" in task:
        raise ValueError(f"{directory / 'actor_prompt.txt'} must be nonempty UTF-8 text without NUL")
    digest = hashlib.sha256()
    for name, content in contents.items():
        digest.update(name.encode("utf-8") + b"\0" + content)
    try:
        recorded_path = directory.relative_to(root).as_posix()
    except ValueError:
        recorded_path = directory.as_posix()
    return {"path": recorded_path, "sha256": digest.hexdigest(),
            "files_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()},
            "task": task, "soul_mode": "replace"}
