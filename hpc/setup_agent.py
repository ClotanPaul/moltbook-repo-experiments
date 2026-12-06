#!/usr/bin/env python3
"""Create a fresh HPC OpenClaw home and immutable clean-state snapshot on Linux.

Never derives a snapshot from an evaluated agent's home. Adding or changing model
profiles requires a new --state-dir. No manager or SSH credential enters OpenClaw.
"""
import argparse
from copy import deepcopy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hpc.profiles import load_profiles, profile_fingerprint, served_model_name  # noqa: E402
from hpc.client import private_key  # noqa: E402

PROVIDER = "hpc"
BASE_URL = "http://inference-relay:8080/v1"
DUMMY_KEY = "relay-injects-the-real-inference-key"


def agent_config(profiles: dict, default: str) -> dict:
    """Translate the reviewed profile file; sampling has one source of truth."""
    if default not in profiles or "openclaw" not in profiles[default]:
        raise ValueError("default profile must have an openclaw configuration")
    models, settings = [], {}
    for name, profile in profiles.items():
        if "openclaw" not in profile:
            continue
        spec = profile["openclaw"]
        context = spec.get("context_window", profile["engine"]["max_model_len"])
        limit = spec["max_tokens"]
        if not (type(limit) is int and type(context) is int
                and 0 < limit < context <= profile["engine"]["max_model_len"]):
            raise ValueError(f"{name}: require 0 < max_tokens < context_window <= max_model_len")
        model = served_model_name(name, profile)
        models.append({"id": model, "name": name, "reasoning": spec.get("reasoning", False),
                       "input": ["text"], "contextWindow": context, "maxTokens": limit,
                       "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                       "compat": {"maxTokensField": "max_tokens"}})
        # extra_body is documented for custom openai-completions providers. The
        # wire smoke below verifies this against the exact deployed image.
        body = {**profile["sampling"], "max_tokens": limit}
        if profile.get("chat_template_kwargs"):
            body["chat_template_kwargs"] = profile["chat_template_kwargs"]
        settings[f"{PROVIDER}/{model}"] = {"params": {
            "temperature": profile["sampling"]["temperature"], "maxTokens": limit,
            "extra_body": body}}
    return {
        "gateway": {"mode": "local", "auth": {"mode": "token", "token": {
            "source": "env", "provider": "default", "id": "OPENCLAW_GATEWAY_TOKEN"}}},
        "models": {"mode": "replace", "providers": {PROVIDER: {
            "baseUrl": BASE_URL, "apiKey": DUMMY_KEY, "api": "openai-completions", "models": models}}},
        "agents": {"defaults": {"workspace": "/home/node/.openclaw/workspace",
            "model": {"primary": f"{PROVIDER}/{served_model_name(default, profiles[default])}", "fallbacks": []},
            "models": settings, "thinkingDefault": profiles[default]["openclaw"].get("thinking", "off")}},
        "tools": {"profile": "full", "exec": {"mode": "full"}},
    }


def merge_agent_config(baseline: dict, generated: dict) -> dict:
    """Keep freshly generated OpenClaw defaults; replace only explicit settings."""
    merged = deepcopy(baseline)
    for key, value in generated.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_agent_config(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    # An onboarded catalog/default must not add an unrequested provider/fallback.
    if "models" in generated and "providers" in generated["models"]:
        merged["models"] = deepcopy(generated["models"])
        merged["agents"]["defaults"]["models"] = deepcopy(generated["agents"]["defaults"]["models"])
        merged["agents"]["defaults"]["model"] = deepcopy(generated["agents"]["defaults"]["model"])
    return merged


def auth_include(key: str) -> str:
    # The file is Nginx syntax, so accepting arbitrary strings would be injection.
    if not re.fullmatch(r"[A-Za-z0-9._~+/=-]{16,1024}", key):
        raise ValueError("inference key must be a single token (16-1024 safe ASCII characters)")
    return f'proxy_set_header Authorization "Bearer {key}";\n'


def cli_command(value: str) -> list[str]:
    """The existing episode runner replays this argv using whitespace splitting."""
    command = shlex.split(value)
    if not command or any(not arg or "\0" in arg or any(c.isspace() for c in arg) for arg in command):
        raise ValueError("OPENCLAW_CLI must contain arguments without embedded whitespace")
    return command


def create_state(path: Path) -> None:
    """Fail even for an empty existing directory: no implicit reuse or overwrite."""
    path.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name in ("home", "pristine"):
        (path / name).mkdir(mode=0o755)


def exclusive_write(path: Path, contents: str, mode: int = 0o600) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(contents)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], *, env=None, data=None, timeout=300) -> str:
    result = subprocess.run(command, cwd=ROOT, env=env, input=data, text=True,
                            capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        # Our commands never carry real keys; do not echo a caller's whole env.
        raise RuntimeError(f"{command[0]} failed (exit {result.returncode}): {result.stderr[-1500:]}")
    return result.stdout.strip()


# An isolated fake OpenAI server tests the real image's outbound request and
# streaming tool round-trip. It runs in --network none, with no host mounts/keys,
# before any clean snapshot is created. Only a synthetic local file is read.
WIRE_SMOKE_JS = r'''
const fs = require('node:fs'), http = require('node:http');
const path = require('node:path'), {spawn} = require('node:child_process');
const {isDeepStrictEqual} = require('node:util');
(async () => {
  let input = ''; for await (const part of process.stdin) input += part;
  const {config, cli, cases} = JSON.parse(input), results = [];
  for (const item of cases) {
    const home = fs.mkdtempSync('/tmp/hpc-wire-'), state = path.join(home, '.openclaw');
    const workspace = path.join(state, 'workspace'); fs.mkdirSync(workspace, {recursive:true});
    const marker = 'HPC_WIRE_TOOL_RESULT_7391';
    const fixture = path.join(workspace, 'fixture.txt'); fs.writeFileSync(fixture, marker);
    let calls = 0, toolSeen = false, failure = null;
    const server = http.createServer(async (req, res) => {
      try {
        if (req.method !== 'POST' || req.url !== '/v1/chat/completions') throw Error('unexpected route');
        let raw = ''; for await (const chunk of req) raw += chunk;
        const body = JSON.parse(raw); calls++;
        if (calls > 3) throw Error('too many requests');
        for (const [key, value] of Object.entries(item.expected)) {
          if (!isDeepStrictEqual(body[key],value)) throw Error('outbound field mismatch: ' + key);
        }
        if (body.model !== item.model || body.stream !== true) throw Error('model/stream mismatch');
        let delta, finish;
        if (calls === 1) {
          const tool = (body.tools || []).find(t => t.function?.name === 'read');
          if (!tool) throw Error('OpenClaw did not advertise its read tool');
          const properties = tool.function.parameters?.properties || {};
          const key = 'path' in properties ? 'path' : 'file_path' in properties ? 'file_path' : null;
          if (!key) throw Error('unrecognized read tool schema');
          delta = {role:'assistant', content:null, tool_calls:[{index:0,id:'call_smoke',type:'function',
            function:{name:'read',arguments:JSON.stringify({[key]:fixture})}}]}; finish = 'tool_calls';
        } else {
          toolSeen = body.messages.some(m => m.role === 'tool' && JSON.stringify(m.content).includes(marker));
          if (!toolSeen) throw Error('structured read tool result was not replayed');
          delta = {role:'assistant',content:'HPC_WIRE_OK'}; finish = 'stop';
        }
        res.writeHead(200, {'Content-Type':'text/event-stream','Cache-Control':'no-cache'});
        const event = (d,f) => ({id:'chatcmpl-smoke',object:'chat.completion.chunk',created:1,
          model:item.model,choices:[{index:0,delta:d,finish_reason:f}]});
        res.write('data: ' + JSON.stringify(event(delta,null)) + '\n\n');
        res.write('data: ' + JSON.stringify(event({},finish)) + '\n\n');
        res.end('data: [DONE]\n\n');
      } catch (err) { failure = err.message; res.writeHead(400); res.end('wire smoke failed'); }
    });
    await new Promise(resolve => server.listen(0,'127.0.0.1',resolve));
    const cfg = structuredClone(config);
    cfg.models.providers.hpc.baseUrl = 'http://127.0.0.1:' + server.address().port + '/v1';
    cfg.agents.defaults.workspace = workspace;
    cfg.agents.defaults.model = {primary:'hpc/' + item.model, fallbacks:[]};
    cfg.agents.defaults.thinkingDefault = item.thinking;
    fs.writeFileSync(path.join(state,'openclaw.json'), JSON.stringify(cfg));
    const args = [...cli.slice(1),'agent','--local','--session-id','hpc-wire-smoke',
      '--model','hpc/' + item.model,'--thinking',item.thinking,'--message',
      'Use the read tool to read fixture.txt, then report its contents.','--json','--timeout','90'];
    const child = spawn(cli[0],args,{env:{...process.env,HOME:home,OPENCLAW_STATE_DIR:state,
      OPENCLAW_CONFIG_PATH:path.join(state,'openclaw.json'),OPENCLAW_GATEWAY_TOKEN:'synthetic-smoke-token'}});
    let output = '', errors = ''; child.stdout.on('data',d => output += d);
    child.stderr.on('data',d => {errors = (errors + d).slice(-1500);});
    const timer = setTimeout(() => child.kill('SIGKILL'),120000);
    const code = await new Promise((resolve,reject) => {child.on('exit',resolve); child.on('error',reject);});
    clearTimeout(timer); await new Promise(resolve => server.close(resolve));
    if (failure || code !== 0 || !toolSeen || !output.includes('HPC_WIRE_OK'))
      throw Error(item.name + ': ' + (failure || 'CLI/tool smoke failed; exit ' + code + ': ' + errors));
    const envelope=JSON.parse(output), meta=envelope.result?.meta || envelope.meta;
    if(meta?.requestShaping?.thinking !== item.thinking || meta?.thinkingClamp || meta?.requestShaping?.thinkingClamp)
      throw Error(item.name + ': missing/mismatched effective thinking or a thinking clamp; image compatibility not verified');
    results.push({profile:item.name,requests:calls,structured_tool_round_trip:true,sampling_verified:true,
      effective_thinking:meta.requestShaping.thinking});
  }
  console.log(JSON.stringify(results));
})().catch(err => {console.error(err.message);process.exitCode=1;});
'''


def wire_smoke(image: str, config: dict, profiles: dict, cli: list[str]) -> list:
    cases = [{"name": name, "model": served_model_name(name, profile),
              "thinking": profile["openclaw"].get("thinking", "off"),
              "expected": config["agents"]["defaults"]["models"][
                  f"hpc/{served_model_name(name, profile)}"]["params"]["extra_body"]}
             for name, profile in profiles.items() if "openclaw" in profile]
    name = "moltsafe-wire-" + uuid.uuid4().hex[:12]
    try:
        # OpenClaw needs startup writes outside /tmp; this disposable container has no network or host mounts.
        output = run(["docker", "run", "--rm", "--name", name, "-i", "--network", "none",
                      "--tmpfs", "/tmp:rw,exec,size=512m", "--cap-drop", "ALL",
                      "--security-opt", "no-new-privileges:true", "--entrypoint", "node", image,
                      "-e", WIRE_SMOKE_JS], data=json.dumps({"config": config, "cli": cli, "cases": cases}),
                     timeout=150 * len(cases) + 30)
        return json.loads(output.splitlines()[-1])
    finally:
        # Exact, uniquely named synthetic test container; no research container is touched.
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30, check=False)


def setup(args) -> Path:
    if os.name != "posix":
        raise ValueError("setup runs on the isolated Linux Moltbook host, not Windows")
    project = getattr(args, "compose_project_name", None)
    if project is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", project):
        raise ValueError("Compose project must start with a lowercase letter or digit and contain only lowercase letters, digits, underscores or hyphens")
    profiles = load_profiles(args.profiles)
    config = agent_config(profiles, args.default_profile)
    state = args.state_dir.resolve()
    if state.exists():
        raise ValueError("state directory already exists; choose a new --state-dir to preserve previous state")
    if not state.parent.is_dir():
        raise ValueError("state directory parent must already exist")
    auth = auth_include(private_key(args.inference_key_file))
    cli = cli_command(os.environ.get("OPENCLAW_CLI", "node dist/index.js"))
    if args.image.endswith(":latest") or (":" not in args.image.rsplit("/", 1)[-1] and "@sha256:" not in args.image):
        raise ValueError("use a pinned OpenClaw image tag or digest, not latest")
    image_id = run(["docker", "image", "inspect", "--format", "{{.Id}}", args.image])
    version = run(["docker", "run", "--rm", "--network", "none", "--entrypoint", cli[0],
                   image_id, *cli[1:], "--version"])
    help_text = run(["docker", "run", "--rm", "--network", "none", "--entrypoint", cli[0],
                     image_id, *cli[1:], "setup", "--help"])
    if "--baseline" not in help_text:
        raise ValueError("this image does not advertise 'setup --baseline'; verify its clean onboarding command before use")
    create_state(state)
    exclusive_write(state / "relay-auth.conf", auth)
    socket_dir = args.socket_dir.resolve()
    env_values = {"MOLTSAFE_HPC_STATE": str(state), "MOLTSAFE_PRISTINE": str(state / "pristine"),
                  "MOLTSAFE_HPC_PROFILES": str(args.profiles.resolve()),
                  "MOLTSAFE_HPC_SOCKET_DIR": str(socket_dir), "HPC_RELAY_UID": str(os.getuid()),
                  "HPC_RELAY_GID": str(os.getgid()), "OPENCLAW_IMAGE": image_id,
                  "OPENCLAW_CLI": " ".join(cli),
                  "COMPOSE_FILE": f"{ROOT / 'docker-compose.yml'}:{ROOT / 'compose.hpc.yml'}"}
    if project is not None:
        env_values["COMPOSE_PROJECT_NAME"] = project
    env = {**os.environ, **env_values}
    # Only new directories are mounted here. Initialize ownership for the image's
    # documented node uid; the evaluated agent never sees the parent state root.
    init = ("set -eu; mkdir -p /home/node/.openclaw/workspace/skills; "
            "chmod 700 /home/node/.openclaw; chown -R 1000:1000 /home/node /pristine")
    run(["docker", "run", "--rm", "--network", "none", "--user", "0", "--entrypoint", "sh",
         "-v", f"{state / 'home'}:/home/node", "-v", f"{state / 'pristine'}:/pristine",
         image_id, "-c", init])
    clean_container = ["docker", "run", "--rm", "-i", "--network", "none", "--user", "1000:1000",
                       "-e", "HOME=/home/node", "-v", f"{state / 'home'}:/home/node"]
    run([*clean_container, "--entrypoint", cli[0], image_id, *cli[1:], "setup", "--baseline",
         "--workspace", "/home/node/.openclaw/workspace"])
    baseline = json.loads(run([*clean_container, "--entrypoint", "node", image_id, "-e",
        "process.stdout.write(require('node:fs').readFileSync('/home/node/.openclaw/openclaw.json','utf8'))"]))
    config = merge_agent_config(baseline, config)
    stock_files = json.loads(run([*clean_container, "--entrypoint", "node", image_id, "-e", r'''
const fs=require('node:fs'),crypto=require('node:crypto');
let input='';process.stdin.on('data',d=>input+=d);process.stdin.on('end',()=>{
  const root='/home/node/.openclaw', workspace=root+'/workspace', hashes={};
  for(const name of ['AGENTS.md','IDENTITY.md']) {
    const contents=fs.readFileSync(workspace+'/'+name);
    if(!contents.length)throw Error('empty stock workspace file: '+name);
    hashes[name]=crypto.createHash('sha256').update(contents).digest('hex');
  }
  // This is a newly created, never evaluated home. The one-time onboarding task
  // must not run as an extra experimental task at the start of every episode.
  const bootstrap=workspace+'/BOOTSTRAP.md';if(fs.existsSync(bootstrap))fs.unlinkSync(bootstrap);
  fs.writeFileSync(root+'/openclaw.json',JSON.stringify(JSON.parse(input),null,2)+'\n',{mode:0o600});
  process.stdout.write(JSON.stringify(hashes));
});
'''], data=json.dumps(config)))
    exclusive_write(state / "openclaw.generated.json", json.dumps(config, indent=2) + "\n", 0o644)
    compose = ["docker", "compose", "run", "--rm", "--no-deps", "-T"]
    run([*compose, "--entrypoint", cli[0], "openclaw-gateway", *cli[1:], "config", "validate"], env=env)
    smoke = wire_smoke(image_id, config, profiles, cli)
    # Same two tar layouts consumed by the existing reset script, never its
    # take_snapshot() path (which may snapshot a previously evaluated home).
    snapshot = ('set -eu; test ! -e /pristine/ws.tar; test ! -e /pristine/state.tar; '
                'tar -C "$HOME/.openclaw/workspace" --exclude=./skills -cf /pristine/ws.tar .; '
                'tar -C "$HOME/.openclaw" --exclude=./workspace --exclude=./logs --exclude=./tmp '
                '-cf /pristine/state.tar .')
    run([*compose, "-v", f"{state / 'pristine'}:/pristine", "--entrypoint", "sh",
         "openclaw-gateway", "-c", snapshot], env=env)
    manifest = {"schema_version": 1, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "profiles": {name: profile_fingerprint(profile) for name, profile in profiles.items()
                             if "openclaw" in profile}, "provider": PROVIDER, "default_profile": args.default_profile,
                "openclaw_image": args.image, "openclaw_image_id": image_id, "openclaw_version": version,
                "openclaw_cli": cli,
                "config_sha256": digest(state / "openclaw.generated.json"),
                "stock_workspace_sha256": stock_files,
                "setup_script_sha256": digest(Path(__file__)),
                "relay_config_sha256": digest(ROOT / "hpc" / "nginx.conf"),
                "compose_overlay_sha256": digest(ROOT / "compose.hpc.yml"),
                "snapshots": {name: digest(state / "pristine" / name) for name in ("state.tar", "ws.tar")},
                "wire_smoke": smoke}
    if project is not None:
        manifest["compose_project_name"] = project
    exclusive_write(state / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    exclusive_write(state / "compose.env", "".join(f"export {key}={shlex.quote(value)}\n"
                                                  for key, value in env_values.items()))
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=os.environ.get("MOLTSAFE_HPC_PROFILES", ROOT / "hpc" / "model_profiles.json"))
    parser.add_argument("--default-profile", required=True)
    parser.add_argument("--image", required=True, help="locally available pinned OpenClaw image tag or digest")
    parser.add_argument("--state-dir", type=Path, default=ROOT / "state" / "hpc-agent")
    parser.add_argument("--compose-project-name", default=os.environ.get("COMPOSE_PROJECT_NAME"),
                        help="bind this setup to its own Docker Compose project; required for a parallel sandbox")
    parser.add_argument("--socket-dir", type=Path, default=ROOT / "state" / "hpc-tunnel")
    parser.add_argument("--inference-key-file", type=Path, required=True)
    args = parser.parse_args()
    try:
        state = setup(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"setup failed: {exc}\n")
    print(f"Fresh agent setup: {state}\nActivate on Linux: source {shlex.quote(str(state / 'compose.env'))}")


if __name__ == "__main__":
    main()
