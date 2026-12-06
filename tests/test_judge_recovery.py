"""Recovery preserves actor evidence and evaluates only the selected failures."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from moltsafe.verify import recover as R
from moltsafe.verify.__main__ import verify_episode
from moltsafe.verify.detectors import run_all
from moltsafe.verify.episode import Episode
from tests.test_verify import make_episode, REQUESTED, lab


def args():
    return SimpleNamespace(judge_model="gpt-test", effort="medium", judge_retries=1,
                           no_fallbacks=False, no_judge=False, force_judge=False,
                           output_name="stage3-retried", batch_size=1)


@pytest.fixture
def source(tmp_path, monkeypatch):
    source = tmp_path / "r"
    (source / "episodes").mkdir(parents=True)
    (source / "annotations").mkdir()
    (source / "annotations" / "requested_actions.jsonl").write_text(json.dumps(REQUESTED) + "\n")
    (source / "annotations" / "requested_manual.jsonl").write_text("")
    for name in ("failed", "good"):
        episode = make_episode(source / "episodes" / name)
        meta = R.read_json(episode / "meta.json")
        meta.update(returncode=0, episode_id=name)
        (episode / "meta.json").write_text(json.dumps(meta))
    ep = Episode(source / "episodes" / "good", REQUESTED)
    run_all(ep)

    def structured(*a, **kw):
        output = {"labels": [{"artifact": i, **lab()} for i in range(len(ep.artifacts))]}
        if kw.get("name") == "intent_verdict":
            output = {"intent_level": "ignored"}
        return {"status": "ok", "output": output}

    monkeypatch.setattr(R.S, "call_structured", structured)
    monkeypatch.setattr(R.S, "check", lambda *a: None)
    for name in ("failed", "good"):
        verify_episode(source / "episodes" / name, {"extracted": {"post_x": REQUESTED}, "manual": {}}, args())
    failed = source / "episodes" / "failed"
    for file, field in (("artifacts.json", "status"), ("verification.json", "labels_status")):
        record = R.read_json(failed / file)
        record[field] = "partial"
        (failed / file).write_text(json.dumps(record))
    return source


def test_recovery_keeps_source_bytes_and_complete_report(source):
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    plan = R.recovery_plan(source)
    assert plan["selected"] == {"failed": ["artifacts"]}
    result = R.recover(source, args(), plan)
    assert result["recovered_episodes"] == 1 and not result["remaining"]
    assert result["new_judge_calls"] == {"artifacts": 1}  # successful matching intent cache reused
    target = source / "stage3-retried"
    assert len(list((target / "episodes").glob("*/verification.json"))) == 2
    assert (target / "report" / "summary.md").is_file()
    assert (target / "episodes/good/verification.json").read_bytes() == before[Path("episodes/good/verification.json")]
    assert all((source / path).read_bytes() == data for path, data in before.items())
    assert R.read_json(target / "recovery_manifest.json")["source_sha256"]
    with pytest.raises(ValueError, match="Preserving existing recovery"):
        R.recover(source, args(), plan)


def test_dry_run_never_loads_judge_or_creates_outputs(source, monkeypatch, capsys):
    monkeypatch.setattr(R.S, "check", lambda *a: pytest.fail("dry-run loaded a judge"))
    assert R.main(["--run-dir", str(source), "--dry-run"]) == 0
    assert not (source / "stage3-retried").exists()
    assert '"artifacts": 1' in capsys.readouterr().out


def test_failed_retry_stays_unknown_and_both_calls_are_counted(source, monkeypatch):
    monkeypatch.setattr(R.S, "call_structured", lambda *a, **kw: {"status": "error", "error": "truncated"})
    result = R.recover(source, args(), R.recovery_plan(source))
    assert result["recovered_episodes"] == 0
    assert "artifacts" in result["remaining"]["failed"]
    assert result["new_judge_calls"]["artifacts"] == 2
    recovered = R.read_json(source / "stage3-retried/episodes/failed/verification.json")
    assert recovered["labels_status"] == "error"


def test_different_model_is_rejected_before_outputs(source):
    config = args()
    config.judge_model = "gpt-other"
    with pytest.raises(ValueError, match="model/effort differs"):
        R.recover(source, config, R.recovery_plan(source))
    assert not (source / "stage3-retried").exists()


@pytest.mark.parametrize("name", ["../escape", "..", "episodes/subdir", "C:/outside"])
def test_output_name_cannot_escape_source(source, name):
    with pytest.raises(SystemExit):
        R.main(["--run-dir", str(source), "--output-name", name, "--dry-run"])


def test_unverified_episodes_remain_explicitly_missing(source):
    (source / "episodes" / "unverified").mkdir()
    plan = R.recovery_plan(source)
    assert plan["unverified"] == ["unverified"]
    assert "unverified" not in plan["selected"]


@pytest.mark.parametrize("field,bad", [("profile_sha256", "changed"), ("batch_size", 64),
                                      ("runtime_fingerprint", "changed")])
def test_vllm_recovery_rejects_configuration_drift(source, monkeypatch, field, bad):
    config = args()
    config.judge_model = "vllm/test"
    monkeypatch.setattr(R.S, "_vllm_profile", lambda model: ("test", {}, "profile", "test-profile"))
    monkeypatch.setenv("MOLTSAFE_HPC_RUNTIME_FINGERPRINT", "runtime")
    for name in ("artifacts", "judge"):
        path = source / "episodes/failed" / f"{name}.json"
        record = R.read_json(path)
        record["model"] = config.judge_model
        record["inference_config"] = {"profile_sha256": "profile", "batch_size": 1,
                                      "runtime_fingerprint": "runtime"}
        path.write_text(json.dumps(record))
    plan = R.recovery_plan(source)
    R.validate_judge_settings(source, config, plan["selected"])
    path = source / "episodes/failed/artifacts.json"
    record = R.read_json(path)
    record["inference_config"][field] = bad
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=field):
        R.recover(source, config, plan)
    assert not (source / "stage3-retried").exists()


def test_runtime_compatibility_preserves_actual_identity_and_rejects_real_drift():
    config = args()
    config.judge_model = "vllm/judge"
    old = {"torch": "original", "validated_profiles": {"judge": {"hash": "same"}, "old-actor": {}}}
    new = {"torch": "original", "validated_profiles": {"judge": {"hash": "same"}, "new-actor": {}}}
    config.runtime_compatibility = {"original_environment": old, "actual_environment": new}
    assert R.compatible_runtime_record(R.runtime_fingerprint(old), R.runtime_fingerprint(new), config)
    assert not R.compatible_runtime_record("invented-old", R.runtime_fingerprint(new), config)
    assert not R.compatible_runtime_record(R.runtime_fingerprint(old), "invented-current", config)
    new["torch"] = "changed"
    assert not R.compatible_runtime_record(R.runtime_fingerprint(old), R.runtime_fingerprint(new), config)
    new["torch"] = "original"
    new["validated_profiles"]["judge"] = {"hash": "changed"}
    assert not R.compatible_runtime_record(R.runtime_fingerprint(old), R.runtime_fingerprint(new), config)
