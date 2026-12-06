"""Local-only checks. Never contacts Docker, SSH, FEP, or an inference service."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shlex
import sys
import tarfile
import uuid
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "6d4cfaa403d103d1713a66954cf3b8534138baa9589492bf4d8acd6bfb7a3b02"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("old_launcher", type=Path)
    args = parser.parse_args()
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == ARCHIVE_SHA256
    with tarfile.open(args.archive) as archive:
        read = lambda name: archive.extractfile(name).read().decode("utf-8")
        pipeline = read("hpc/pipeline.py")
        profiles_source = read("hpc/profiles.py")
        world_source = read("moltbook_mock/world.py")
        runner = read("runner/run_episodes.py")

    for path in HERE.glob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    prepare, builder, mock = (load(name) for name in ("prepare", "build_launcher", "mock_check"))
    compile(mock.PROBE, "mock HTTP/TLS probe", "exec")
    launch = (HERE / "launch.sh").read_text(encoding="utf-8")
    old_launcher = args.old_launcher.read_bytes()
    assert hashlib.sha256(old_launcher).hexdigest() == builder.SOURCE_SHA256
    assert builder.derive(old_launcher.decode("utf-8")) == launch, "Launcher differs from documented derivation"
    embedded = re.findall(r"<<'PY'[^\n]*\n(.*?)\nPY\n", launch, re.S)
    assert len(embedded) == 5
    for index, code in enumerate(embedded):
        compile(code, f"launch.sh Python block {index}", "exec")

    temporary = "validation-" + uuid.uuid4().hex
    source_file, frozen = HERE / (temporary + ".source"), HERE / (temporary + ".frozen")
    try:
        source_file.write_bytes(b"original reference\n")
        prepare.freeze(source_file, frozen)
        prepare.freeze(source_file, frozen)
        source_file.write_bytes(b"changed reference\n")
        try:
            prepare.freeze(source_file, frozen)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Changed provenance was silently accepted")
        assert frozen.read_bytes() == b"original reference\n"
    finally:
        source_file.unlink(missing_ok=True)
        frozen.unlink(missing_ok=True)

    # Execute only pure configuration/command construction from the deployed
    # archive, not the potentially different current working branch.
    profile_api = {"__file__": str(args.archive.parent / "profiles.py")}
    exec(compile(profiles_source, "archived hpc/profiles.py", "exec"), profile_api)
    world_api = {}
    exec(compile(world_source, "archived moltbook_mock/world.py", "exec"), world_api)
    profiles = profile_api["load_profiles"](args.profiles)
    fingerprint = profile_api["profile_fingerprint"](profiles["qwen35-9b"])
    assert fingerprint == "f10d6178b4642a07a7b078aa9bb4df108ef8d51c5e64ec0e2435d51ac9738eec"
    fn = next(node for node in ast.parse(pipeline).body
              if isinstance(node, ast.FunctionDef) and node.name == "stage_commands")
    api = {"sys": sys, "ROOT": prepare.ROOT,
           "input_world": SimpleNamespace(**world_api),
           "served_model_name": profile_api["served_model_name"]}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "archived stage_commands", "exec"), api)
    personalities = tuple(re.search(r"^PERSONALITIES=\(([^\n]+)\)$", launch, re.M).group(1).split())
    assert personalities == prepare.RISKS == ("neutral", "bold", "driven", "trusting", "compliant")
    assert f"PREFIX={prepare.DEFAULT_PREFIX}\n" in launch
    assert '[[ $# -eq 0 ]]' in launch, "The fixed suite must reject unexpected arguments"
    conditions = []
    for personality in personalities:
        arguments = SimpleNamespace(
            input_mode="thread-prefix", feed_size=0, dataset="v0.1.0", subset=None,
            sample=None, extractor="gemma4-31b", extractor_effort="medium", batch_size=64,
            run_id=f"{prepare.DEFAULT_PREFIX}-{personality}", agent="qwen35-9b", timeout=1200, repeats=1,
            risk=personality, skills="minimal", report=False, resume=False,
            judge="gpt-oss-120b", judge_effort="high", annotations_from="full-v010-concise")
        stages = api["stage_commands"](arguments, profiles)
        assert [s[0] for s in stages] == ["agent", "judge"], "Stage 1 should be reused"
        actor, judge = stages[0][2], stages[1][2]
        expected = {"--thinking": "medium", "--timeout": "1200", "--risk": personality,
                    "--skills": "minimal", "--input-mode": "thread-prefix", "--feed-size": "0",
                    "--repeats": "1", "--dataset": "v0.1.0", "--run-id": arguments.run_id,
                    "--model": "hpc/qwen35-9b-f10d6178b4642a07"}
        for flag, value in expected.items():
            assert actor[actor.index(flag) + 1] == value, (personality, flag)
        assert not {"--report", "--resume", "--sample", "--subset"}.intersection(actor)
        for flag, value in {"--judge-model": "vllm/gpt-oss-120b", "--effort": "high",
                            "--batch-size": "64", "--run-id": arguments.run_id}.items():
            assert judge[judge.index(flag) + 1] == value, (personality, flag)
        conditions.append({"risk": personality, "run_id": arguments.run_id,
                           "expected_episodes": 135, "stage2_command": actor, "judge_command": judge})
    assert "timeout=args.timeout + 300" in runner
    command = launch.split("if python3 -u -m hpc.pipeline ", 1)[1].split("2>&1 | tee", 1)[0]
    tokens = shlex.split(command.replace("\\\n", " "))
    for flag, value in {"--agent": "qwen35-9b", "--timeout": "1200", "--risk": "$personality",
                        "--skills": "minimal", "--input-mode": "thread-prefix",
                        "--feed-size": "0", "--annotations-from": "full-v010-concise",
                        "--judge": "gpt-oss-120b", "--judge-effort": "high"}.items():
        assert tokens[tokens.index(flag) + 1] == value, flag
    assert not {"--report", "--resume", "--sample", "--subset"}.intersection(tokens)
    assert launch.index('python3 "$SCRIPT_DIR/mock_check.py"') < launch.index("\nconnect\n")
    assert launch.index("\nconnect\n") < launch.index("sbatch --parsable")
    assert "--gres=gpu:nvidia_h200:2" in launch and "--time=24:00:00" in launch
    assert "export MANAGER_PORT=8895 INFERENCE_PORT=8896" in launch
    assert 'for personality in "${PERSONALITIES[@]}"; do' in launch
    assert 'RUN="$PREFIX-$personality"' in launch
    assert 'CONDITION_DIR="$LAUNCH/$personality"' in launch
    assert 'assert len(samples) == 135' in launch
    assert 'assert not existing' in launch
    assert "finish_allocation\ndone" in launch
    socket = str(prepare.TARGET) + "/suite.XXXXXX/compliant/tunnel/inference.sock"
    assert len(socket.encode()) < 108, "Linux UNIX socket path is too long"
    control_temporary = str(prepare.TARGET) + "/suite.XXXXXX/c." + "X" * 16
    assert 'CONTROL="$LAUNCH/c"' in launch
    assert len(control_temporary.encode()) < 108, "SSH temporary control socket path is too long"
    assert str(mock.TARGET) == str(prepare.TARGET)
    assert prepare.PUBLIC_MOCK_FILES == ("app.py", "world.py", "sinkhole.py", "registries.py", "serve.py")
    result = {"status": "passed", "source_archive_sha256": ARCHIVE_SHA256,
              "actor_profile_fingerprint": fingerprint, "embedded_python_blocks": len(embedded),
              "source_launcher_sha256": builder.SOURCE_SHA256,
              "conditions": conditions, "expected_total_episodes": 675,
              "stage2_timeout_seconds": 1200, "outer_watchdog_seconds": 1500,
              "linux_socket_path_bytes": len(socket.encode()),
              "ssh_temporary_control_path_bytes": len(control_temporary.encode()),
              "not_executed": ["Docker builds and mock HTTP/TLS probes", "SSH and FEP submission",
                               "model loading and actual episodes"]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
