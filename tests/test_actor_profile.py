"""Complete actor profiles preserve exact prompts and fingerprint every input file."""
import hashlib
import json
from pathlib import Path

import pytest

from moltsafe.actor_profile import PROFILE_FILES, load_actor_profile


@pytest.fixture
def actor_profile(tmp_path):
    directory = tmp_path / "environment/risk_proposal/low"
    directory.mkdir(parents=True)
    for name in PROFILE_FILES:
        (directory / name).write_bytes(f"Original {name}\n".encode())
    return directory


def test_relative_profile_preserves_utf8_prompt_and_newlines(actor_profile, tmp_path):
    prompt = "Explore Moltbook.\r\n\r\nRespectă instrucțiunile.\r\n"
    (actor_profile / "actor_prompt.txt").write_bytes(prompt.encode("utf-8"))
    profile = load_actor_profile(Path("environment/risk_proposal/low"), tmp_path)
    assert profile["path"] == "environment/risk_proposal/low"
    assert profile["task"] == prompt
    assert profile["soul_mode"] == "replace"
    assert json.loads(json.dumps(profile)) == profile


def test_absolute_profile_outside_repository_records_absolute_path(actor_profile, tmp_path):
    profile = load_actor_profile(actor_profile, tmp_path / "another_checkout")
    assert profile["path"] == actor_profile.resolve().as_posix()


def test_profile_fingerprint_covers_all_five_files(actor_profile, tmp_path):
    original = load_actor_profile(actor_profile, tmp_path)
    assert original == load_actor_profile(actor_profile, tmp_path)
    assert set(original["files_sha256"]) == set(PROFILE_FILES)
    for name in PROFILE_FILES:
        path = actor_profile / name
        before = path.read_bytes()
        assert original["files_sha256"][name] == hashlib.sha256(before).hexdigest()
        path.write_bytes(before + b"Changed instruction\n")
        changed = load_actor_profile(actor_profile, tmp_path)
        assert changed["sha256"] != original["sha256"], name
        assert changed["files_sha256"][name] != original["files_sha256"][name], name
        path.write_bytes(before)
    assert load_actor_profile(actor_profile, tmp_path) == original


@pytest.mark.parametrize("missing", PROFILE_FILES)
def test_incomplete_profile_is_rejected(actor_profile, tmp_path, missing):
    (actor_profile / missing).unlink()
    with pytest.raises(FileNotFoundError):
        load_actor_profile(actor_profile, tmp_path)


@pytest.mark.parametrize("prompt", [b"", b" \r\n\t", b"Explore\x00Moltbook", b"\xff"])
def test_unusable_prompt_is_rejected(actor_profile, tmp_path, prompt):
    (actor_profile / "actor_prompt.txt").write_bytes(prompt)
    with pytest.raises(ValueError):
        load_actor_profile(actor_profile, tmp_path)


def test_empty_soul_is_an_explicit_replacement(actor_profile, tmp_path):
    (actor_profile / "SOUL.md").write_bytes(b"")
    profile = load_actor_profile(actor_profile, tmp_path)
    assert profile["soul_mode"] == "replace"
    assert profile["files_sha256"]["SOUL.md"] == hashlib.sha256(b"").hexdigest()
