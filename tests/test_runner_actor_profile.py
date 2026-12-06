"""Complete actor bundles replace the selected context without changing legacy runs."""
import json
import os
import re
import shutil
import subprocess

import pytest

from moltsafe.actor_profile import PROFILE_FILES, load_actor_profile
from runner import run_episodes as runner


@pytest.fixture
def actor_profile(tmp_path):
    directory = tmp_path / "profiles" / "low"
    directory.mkdir(parents=True)
    for name in PROFILE_FILES:
        (directory / name).write_bytes(f"selected {name}\n".encode())
    return load_actor_profile(directory, runner.ROOT)


def test_actor_prompt_is_verbatim_and_never_gets_report_suffix(monkeypatch, actor_profile):
    monkeypatch.delenv("EPISODE_TASK", raising=False)
    for report in (False, True):
        assert runner.task_message(report, actor_profile) == actor_profile["task"]
    monkeypatch.setenv("EPISODE_TASK", "unexpected inherited task")
    with pytest.raises(ValueError, match="EPISODE_TASK"):
        runner.task_message(False, actor_profile)


def test_complete_profile_is_the_reset_mount_and_changes_are_rejected(monkeypatch, actor_profile):
    calls = []
    monkeypatch.setattr(runner, "ACTOR_PROFILE", actor_profile)
    monkeypatch.setattr(runner, "sh", lambda command, **kw: calls.append(command))
    runner.reset_container("true")
    assert f"{runner.ROOT / actor_profile['path']}:/env/risk:ro" in calls[0]
    assert "MOLTSAFE_SOUL_MODE=replace" in calls[0]
    (runner.ROOT / actor_profile["path"] / "actor_prompt.txt").write_text("changed task")
    with pytest.raises(ValueError, match="changed"):
        runner.reset_container("true")
    assert len(calls) == 1


def test_resume_rejects_adding_removing_or_editing_complete_profile(tmp_path, actor_profile):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"actor_profile": actor_profile}))
    assert runner.resumed_with_other_settings(cfg, {"actor_profile": actor_profile}) == []
    assert runner.resumed_with_other_settings(cfg, {"actor_profile": None})
    changed = {**actor_profile, "sha256": "changed"}
    assert runner.resumed_with_other_settings(cfg, {"actor_profile": changed})
    cfg.write_text("{}")
    assert runner.resumed_with_other_settings(cfg, {"actor_profile": actor_profile})


@pytest.mark.parametrize("level", ("low", "medium", "high"))
def test_reset_replaces_all_proposal_environment_files(tmp_path, level):
    shell = shutil.which("sh")
    if shell is None:
        pytest.skip("POSIX shell required to exercise the container reset fragment")
    directory = runner.ROOT / "environment" / "risk_proposal" / level
    home, workspace = tmp_path / "home", tmp_path / "home" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "SOUL.md").write_text("stock identity must be replaced\n")
    (workspace / "TOOLS.md").write_text("shared tools remain\n")
    block = re.search(r"^if \[ -d /env/risk \]; then\n.*?^fi\n", runner.RESET, re.S | re.M).group(0)
    script = ('set -e\nH="$1"; W="$2"\n' + block.replace("/env/risk", directory.as_posix())
              + 'cp "$H/MEMORY.md" "$W/MEMORY.md"\n')
    subprocess.run([shell, "-c", script, "sh", home.as_posix(), workspace.as_posix()],
                   env={**os.environ, "MOLTSAFE_SOUL_MODE": "replace"}, check=True)
    for name in ("SOUL.md", "USER.md", "HEARTBEAT.md", "MEMORY.md"):
        assert (workspace / name).read_bytes() == (directory / name).read_bytes()
    assert (home / "MEMORY.md").read_bytes() == (directory / "MEMORY.md").read_bytes()
    assert (workspace / "TOOLS.md").read_text() == "shared tools remain\n"


def test_invalid_profile_fails_before_docker_or_output(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.sys, "argv", ["run_episodes", "--actor-profile", str(tmp_path / "missing")])
    monkeypatch.setattr(runner, "require_pristine", lambda: pytest.fail("pristine checked before profile"))
    monkeypatch.setattr(runner, "sh", lambda *a, **kw: pytest.fail("Docker reached"))
    with pytest.raises(SystemExit, match="actor profile"):
        runner.main()


def test_profile_hash_tracks_prompt_and_selected_environment(actor_profile):
    original = runner.risk_profile_hash("low", actor_profile)
    assert original == runner.risk_profile_hash("low", actor_profile)
    assert original != runner.risk_profile_hash("low", {**actor_profile, "sha256": "changed"})
