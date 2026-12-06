"""Contracts for fresh agent setup; no GPUs, real keys, or research outputs."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

import pytest

from hpc.setup_agent import agent_config, auth_include, cli_command, create_state, exclusive_write, merge_agent_config, wire_smoke
from hpc import setup_agent as S
from hpc.profiles import served_model_name


@pytest.fixture
def profiles():
    return {
        "agent_a": {"model": "example/agent-a", "revision": "a" * 40,
                    "engine": {"max_model_len": 65536}, "sampling": {"temperature": 0, "top_p": 1, "seed": 17},
                    "chat_template_kwargs": {"enable_thinking": True},
                    "openclaw": {"context_window": 65536, "max_tokens": 8192,
                                 "reasoning": True, "thinking": "medium"}},
        "agent_b": {"model": "example/agent-b", "revision": "b" * 40,
                    "engine": {"max_model_len": 32768}, "sampling": {"temperature": 0, "top_p": 1, "seed": 23},
                    "openclaw": {"max_tokens": 4096, "reasoning": False, "thinking": "off"}},
        "judge": {"model": "example/judge", "revision": "c" * 40,
                  "engine": {"max_model_len": 32768}, "sampling": {"temperature": 0, "top_p": 1, "seed": 17}},
    }


def test_all_agent_profiles_have_distinct_explicit_models_and_no_fallback(profiles):
    config = agent_config(profiles, "agent_a")
    defaults = config["agents"]["defaults"]
    expected = {f"hpc/{served_model_name(name, profiles[name])}" for name in ("agent_a", "agent_b")}
    assert set(defaults["models"]) == expected
    assert defaults["model"] == {"primary": f"hpc/{served_model_name('agent_a', profiles['agent_a'])}",
                                 "fallbacks": []}
    assert set(config["models"]["providers"]) == {"hpc"}
    assert all(model["input"] == ["text"] for model in config["models"]["providers"]["hpc"]["models"])


def test_generation_settings_come_from_each_profile_without_mutation(profiles):
    original = deepcopy(profiles)
    config = agent_config(profiles, "agent_a")
    for name in ("agent_a", "agent_b"):
        model = f"hpc/{served_model_name(name, profiles[name])}"
        body = config["agents"]["defaults"]["models"][model]["params"]["extra_body"]
        assert {key: body[key] for key in ("temperature", "top_p", "seed")} == profiles[name]["sampling"]
        assert body["max_tokens"] == profiles[name]["openclaw"]["max_tokens"]
    assert profiles == original
    assert "manager" not in json.dumps(config)
    assert "ssh" not in json.dumps(config)


@pytest.mark.parametrize("context,output", [(8192, 8192), (65537, 8192), (65536, 0), (True, 1)])
def test_invalid_context_contract_fails_before_setup(profiles, context, output):
    profiles["agent_a"]["openclaw"].update(context_window=context, max_tokens=output)
    with pytest.raises(ValueError, match="max_tokens"):
        agent_config(profiles, "agent_a")


def test_nonagent_default_rejected(profiles):
    with pytest.raises(ValueError, match="openclaw"):
        agent_config(profiles, "judge")


def test_fresh_baseline_defaults_preserved_without_old_model_fallbacks(profiles):
    baseline = {"agents": {"defaults": {"bootstrapMaxChars": 20000,
                "model": {"primary": "old/model", "fallbacks": ["old/fallback"]},
                "models": {"old/model": {}}}}, "meta": {"lastTouchedVersion": "test"}}
    original = deepcopy(baseline)
    merged = merge_agent_config(baseline, agent_config(profiles, "agent_a"))
    assert merged["meta"] == baseline["meta"]
    assert merged["agents"]["defaults"]["bootstrapMaxChars"] == 20000
    assert "skipBootstrap" not in merged["agents"]["defaults"]
    assert merged["agents"]["defaults"]["model"]["fallbacks"] == []
    assert "old/model" not in merged["agents"]["defaults"]["models"]
    assert baseline == original


def test_existing_state_is_never_reused_or_modified(tmp_path):
    state = tmp_path / "research-state"
    create_state(state)
    evidence = state / "home" / "keep.txt"
    evidence.write_text("old research evidence")
    with pytest.raises(FileExistsError):
        create_state(state)
    assert evidence.read_text() == "old research evidence"


def test_exclusive_write_preserves_existing_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    exclusive_write(path, "original")
    with pytest.raises(FileExistsError):
        exclusive_write(path, "replacement")
    assert path.read_text() == "original"


@pytest.mark.parametrize("key", ['a' * 20 + '"; include evil;', "a" * 20 + "\n", "a" * 20 + "$host", "short"])
def test_relay_key_cannot_inject_nginx_configuration(key):
    with pytest.raises(ValueError, match="single token"):
        auth_include(key)


def test_relay_key_is_only_inserted_as_fixed_bearer_header():
    assert auth_include("synthetic-inference-key-123") == (
        'proxy_set_header Authorization "Bearer synthetic-inference-key-123";\n')


@pytest.mark.parametrize("value", ["", 'node "path with spaces.js"', "node '\x00'"])
def test_setup_rejects_cli_that_existing_runner_cannot_replay(value):
    with pytest.raises(ValueError, match="OPENCLAW_CLI"):
        cli_command(value)


def test_setup_cli_matches_existing_runner_splitting():
    command = cli_command("node dist/index.js")
    assert " ".join(command).split() == command


@pytest.mark.parametrize("project", [None, "moltsafe-hs-qwen35"])
def test_setup_records_project_and_exports_it_to_compose_without_changing_legacy_setup(
    monkeypatch, tmp_path, profiles, project
):
    # Simulate Linux ownership calls without changing pathlib's host platform.
    platform_os = SimpleNamespace(**vars(os))
    platform_os.name = "posix"
    platform_os.getuid = platform_os.getgid = lambda: 1000
    monkeypatch.setattr(S, "os", platform_os)
    monkeypatch.delenv("COMPOSE_PROJECT_NAME", raising=False)
    monkeypatch.setattr(S, "load_profiles", lambda path: profiles)
    monkeypatch.setattr(S, "private_key", lambda path: "synthetic-inference-key-123")
    monkeypatch.setattr(S, "wire_smoke", lambda *args: [{"profile": "agent_a"}])
    args = SimpleNamespace(profiles=tmp_path / "profiles.json", default_profile="agent_a",
                           state_dir=tmp_path / "prepared", socket_dir=tmp_path / "socket",
                           inference_key_file=tmp_path / "key", image="synthetic:reviewed",
                           compose_project_name=project)
    compose_environments = []

    def fake_docker(command, *, env=None, data=None, timeout=300):
        if command[:3] == ["docker", "image", "inspect"]:
            return "sha256:" + "a" * 64
        if command[-1] == "--version":
            return "synthetic-version"
        if command[-2:] == ["setup", "--help"]:
            return "setup --baseline"
        if "readFileSync('/home/node/.openclaw/openclaw.json'" in command[-1]:
            return "{}"
        if data is not None:
            return json.dumps({"AGENTS.md": "synthetic-agent", "IDENTITY.md": "synthetic-identity"})
        if command[:2] == ["docker", "compose"]:
            compose_environments.append(dict(env))
            if "tar -C" in command[-1]:
                for name in ("state.tar", "ws.tar"):
                    (args.state_dir / "pristine" / name).write_bytes(b"synthetic snapshot")
        return ""

    monkeypatch.setattr(S, "run", fake_docker)
    state = S.setup(args)
    manifest = json.loads((state / "manifest.json").read_text())
    activation = (state / "compose.env").read_text()
    assert len(compose_environments) == 2
    if project is None:
        assert "compose_project_name" not in manifest
        assert "COMPOSE_PROJECT_NAME" not in activation
        assert all("COMPOSE_PROJECT_NAME" not in env for env in compose_environments)
    else:
        assert manifest["compose_project_name"] == project
        assert f"export COMPOSE_PROJECT_NAME={project}\n" in activation
        assert all(env["COMPOSE_PROJECT_NAME"] == project for env in compose_environments)


@pytest.mark.parametrize("project", ["", "Primary", "wrong project", "../primary", "-primary"])
def test_setup_rejects_invalid_project_before_loading_profiles_or_running_docker(monkeypatch, project):
    monkeypatch.setattr(S, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(S, "load_profiles", lambda *args: pytest.fail("profiles were loaded"))
    monkeypatch.setattr(S, "run", lambda *args, **kwargs: pytest.fail("Docker was called"))
    with pytest.raises(ValueError, match="Compose project"):
        S.setup(SimpleNamespace(compose_project_name=project))


@pytest.mark.parametrize("inherited,explicit,expected", [
    (None, None, None),
    ("inherited-project", None, "inherited-project"),
    ("inherited-project", "explicit-project", "explicit-project"),
])
def test_setup_cli_records_explicit_or_inherited_project(monkeypatch, inherited, explicit, expected):
    monkeypatch.delenv("COMPOSE_PROJECT_NAME", raising=False)
    if inherited is not None:
        monkeypatch.setenv("COMPOSE_PROJECT_NAME", inherited)
    argv = ["setup-agent", "--default-profile", "agent_a", "--image", "synthetic:reviewed",
            "--inference-key-file", "synthetic-key"]
    if explicit is not None:
        argv.extend(["--compose-project-name", explicit])
    monkeypatch.setattr(sys, "argv", argv)
    captured = []

    def capture_setup(args):
        captured.append(args)
        return Path("synthetic-prepared-state")

    monkeypatch.setattr(S, "setup", capture_setup)
    S.main()
    assert captured[0].compose_project_name == expected


@pytest.mark.skipif(not os.environ.get("HPC_TEST_OPENCLAW_IMAGE"), reason="opt-in exact OpenClaw image smoke")
def test_actual_openclaw_emits_sampling_and_replays_structured_tools(profiles):
    result = wire_smoke(os.environ["HPC_TEST_OPENCLAW_IMAGE"], agent_config(profiles, "agent_a"),
                       profiles, ["node", "dist/index.js"])
    assert {item["profile"] for item in result} == {"agent_a", "agent_b"}
    assert all(item["structured_tool_round_trip"] and item["sampling_verified"] for item in result)


@pytest.mark.skipif(not os.environ.get("HPC_TEST_OPENCLAW_IMAGE"), reason="opt-in exact OpenClaw image smoke")
def test_actual_openclaw_baseline_creates_stock_workspace():
    script = r'''
const fs=require('node:fs'),{spawnSync}=require('node:child_process');
const home='/tmp/clean-home';fs.mkdirSync(home);
const env={...process.env,HOME:home,OPENCLAW_STATE_DIR:home+'/.openclaw',
  OPENCLAW_CONFIG_PATH:home+'/.openclaw/openclaw.json'};
const r=spawnSync('node',['dist/index.js','setup','--baseline','--workspace',home+'/.openclaw/workspace'],
  {env,encoding:'utf8',timeout:90000});
if(r.status!==0)throw Error(r.stderr||r.stdout);
for(const name of ['AGENTS.md','IDENTITY.md']) {
  if(!fs.readFileSync(home+'/.openclaw/workspace/'+name).length)throw Error('empty '+name);
}
console.log('stock workspace created by the actual image');
'''
    result = subprocess.run(["docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp",
                             "--entrypoint", "node", os.environ["HPC_TEST_OPENCLAW_IMAGE"], "-e", script],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(os.environ.get("HPC_TEST_DOCKER") != "1", reason="opt-in isolated Docker integration")
@pytest.mark.parametrize("project", [None, "moltsafe-hs-qwen35"])
def test_merged_compose_preserves_internal_agent_network_and_separate_home(tmp_path, project):
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "MOLTSAFE_HPC_STATE": str(tmp_path / "state"),
           "MOLTSAFE_HPC_SOCKET_DIR": str(tmp_path / "tunnel"),
           "OPENCLAW_IMAGE": "synthetic-openclaw:review", "OPENCLAW_GATEWAY_TOKEN": "synthetic-token"}
    env.pop("COMPOSE_PROJECT_NAME", None)
    if project is not None:
        env["COMPOSE_PROJECT_NAME"] = project
    result = subprocess.run(["docker", "compose", "-f", "docker-compose.yml", "-f", "compose.hpc.yml",
                             "config", "--format", "json"], cwd=root, env=env, capture_output=True,
                            text=True, timeout=30, check=True)
    config = json.loads(result.stdout)
    assert config["name"] == (project or "moltsafe-hs")
    assert config["networks"]["agentnet"]["name"] == f"{config['name']}_agentnet"
    agent, relay = (config["services"][name] for name in ("openclaw-gateway", "inference-relay"))
    assert set(agent["networks"]) == set(relay["networks"]) == {"agentnet"}
    assert config["networks"]["agentnet"]["internal"] is True
    assert not relay.get("ports") and not agent.get("ports")
    homes = [v for v in agent["volumes"] if v["target"] == "/home/node"]
    assert len(homes) == 1 and homes[0]["source"].replace("\\", "/").endswith("/state/home")
    assert agent["environment"]["OPENROUTER_API_KEY"] == ""
    assert "inference-relay" in agent["environment"]["NO_PROXY"].split(",")
    assert all("relay-auth" not in v["source"] and "tunnel" not in v["source"] for v in agent["volumes"])


@pytest.mark.skipif(os.environ.get("HPC_TEST_DOCKER") != "1", reason="opt-in isolated Docker integration")
def test_real_nginx_fixed_unix_upstream_rejects_other_routes_and_replaces_auth(tmp_path):
    """No host ports or external network; synthetic key/backend and owned resources."""
    prefix = "moltsafe-relay-test-" + uuid.uuid4().hex[:10]
    backend, relay = prefix + "-backend", prefix + "-relay"
    image = "nginx:1.28.2-alpine@sha256:5b4900b042ccfa8b0a73df622c3a60f2322faeb2be800cbee5aa7b44d241649e"
    conf = Path(__file__).resolve().parents[1] / "hpc" / "nginx.conf"
    auth = tmp_path / "auth.conf"
    auth.write_text(auth_include("synthetic-inference-key-123"), encoding="utf-8")
    server = tmp_path / "backend.py"
    server.write_text('''
import http.server, json, os, socketserver
os.chmod('/tunnel', 0o777)
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        body = json.dumps({'path': self.path, 'authorization': self.headers.get('Authorization'),
                          'untrusted': self.headers.get('X-Untrusted')}).encode()
        self.send_response(200); self.send_header('Content-Length', str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        data = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
        self.wfile.write(b'data: {"content":"ok"}\\n\\ndata: [DONE]\\n\\n'); self.wfile.flush()
with socketserver.UnixStreamServer('/tunnel/inference.sock', Handler) as server:
    os.chmod('/tunnel/inference.sock', 0o666)
    server.serve_forever()
''', encoding="utf-8")

    def docker(*args, check=True):
        return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=45, check=check)

    try:
        docker("network", "create", "--internal", prefix)
        docker("volume", "create", prefix)
        docker("run", "--pull", "never", "-d", "--name", backend, "--network", prefix,
               "-v", f"{prefix}:/tunnel", "-v", f"{server}:/backend.py:ro", "python:3.12.10-slim",
               "python", "/backend.py")
        docker("run", "--pull", "never", "-d", "--name", relay, "--network", prefix,
               "--user", "1000:1000", "--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges:true", "-v", f"{prefix}:/tunnel:ro",
               "-v", f"{conf}:/etc/nginx/nginx.conf:ro", "-v", f"{auth}:/etc/nginx/relay-auth.conf:ro",
               "--entrypoint", "nginx", image, "-g", "daemon off;")
        client = '''
import json, urllib.request, urllib.error
base = 'http://RELAY:8080'
req = urllib.request.Request(base + '/v1/models', headers={
    'Authorization':'Bearer ATTACKER', 'X-Untrusted':'must-not-pass'})
with urllib.request.urlopen(req, timeout=3) as r: body = json.load(r)
assert body == {'path':'/v1/models','authorization':'Bearer synthetic-inference-key-123','untrusted':None}, body
for path, method, status in [('/admin/load','POST',404),('/health','GET',404),
                            ('/v1/models','POST',405),('/v1/chat/completions','GET',405),
                            ('/v1/completions','POST',404),('/v1/models/','GET',404)]:
    req = urllib.request.Request(base + path, method=method)
    try: urllib.request.urlopen(req, timeout=3); raise AssertionError(path + ' was accepted')
    except urllib.error.HTTPError as e: assert e.code == status, (path,e.code)
req = urllib.request.Request(base + '/v1/chat/completions', data=b'{"stream":true}',
                             headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=3) as r:
    assert r.headers['Content-Type'] == 'text/event-stream'
    assert r.read() == b'data: {"content":"ok"}\\n\\ndata: [DONE]\\n\\n'
print('fixed upstream, route/method isolation, header replacement, SSE passed')
'''.replace("RELAY", relay)
        deadline = time.monotonic() + 20
        while True:
            result = docker("exec", backend, "python", "-c", client, check=False)
            if result.returncode == 0:
                break
            if time.monotonic() > deadline:
                pytest.fail(result.stderr + docker("logs", relay, check=False).stderr)
            time.sleep(0.25)
    finally:
        # These exact names are generated only for this test.
        docker("rm", "-f", relay, backend, check=False)
        docker("volume", "rm", prefix, check=False)
        docker("network", "rm", prefix, check=False)
