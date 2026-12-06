#!/usr/bin/env bash
# Site-specific launcher adapted from the supplied context-scenarios-003 example.
# Run `prepare` once on the Moltbook VM, then `run` inside tmux. No extraction.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"
BASE=/home/ubuntu/moltsafe-transfer
FEP=paul_ioan.clotan@fep.grid.pub.ro
REMOTE=/export/projects/nlp/moltbook/moltsafe-compliant-minimal-001
OLD_REMOTE=/export/projects/nlp/moltbook/moltsafe-hpc
RUN=compliant-minimal-001
PROJECT=moltsafe-compliant-minimal-001
PROFILES="$ROOT/state/reference/hpc_profiles.json"
AGENT_STATE="$ROOT/state/hpc-agent"
KEYS="$BASE/state/hpc-private"
CONTROL="$ROOT/state/fep-control"

[[ "$ROOT" == /home/ubuntu/moltsafe-compliant-minimal-001 ]] || {
    echo "Extract into /home/ubuntu/moltsafe-compliant-minimal-001 first." >&2; exit 1;
}
[[ ${1:-} == prepare || ${1:-} == run ]] || { echo "Usage: bash hpc/launch_compliant.sh prepare|run"; exit 2; }
[[ $(id -u) == 1000 ]] || { echo "This sandbox expects the existing ubuntu uid 1000." >&2; exit 1; }
source "$BASE/.venv/bin/activate"
# Do not inherit experiment overrides or another checkout's Compose activation.
unset EPISODE_TASK AGENT_EXTRA_ARGS FS_EXTRA_ROOTS OPENCLAW_READY_CMD
unset COMPOSE_FILE COMPOSE_PROJECT_NAME SKILLS_DIR MOLTSAFE_SERVICE_LOG_ROOT MOLTSAFE_SKILLS_BUILD_DIR
unset OPENCLAW_IMAGE OPENCLAW_CLI OPENCLAW_GATEWAY_TOKEN HPC_NGINX_IMAGE
mkdir -p state
exec 9>state/compliant-launch.lock
flock -n 9 || { echo "Another prepare/launch is active in this deployment." >&2; exit 1; }
sha256sum -c TRANSFER_SHA256SUMS >state/transfer-check.log
python3 -c 'import anthropic, openai, httpx, jsonschema, zstandard, fastapi'

MASTER_STARTED=0
JOB_ID=
LAUNCH=
cleanup() {
    result=$?
    trap - EXIT INT TERM
    set +e
    if [[ -n "$JOB_ID" ]]; then
        # Only the job submitted by this invocation is cancelled, including on failure.
        ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "scancel $JOB_ID"
        if [[ $? != 0 ]]; then
            echo "Could not release job $JOB_ID. On FEP run: scancel $JOB_ID" >&2
            result=1
        fi
        # Keep cluster evidence alongside launcher records even if the pipeline failed.
        ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "bash -s -- '$REMOTE' '$JOB_ID'" \
            >"$LAUNCH/cluster.tar.gz" <<'BASH'
set -euo pipefail
cd "$1"
job="$2"
for attempt in {1..12}; do
    [[ -z $(squeue -h -j "$job" -o '%T') ]] && break
    sleep 5
done
paths=()
[[ ! -d "state/hpc-jobs/$job" ]] || paths+=("state/hpc-jobs/$job")
[[ ! -f "slurm-manager-$job.log" ]] || paths+=("slurm-manager-$job.log")
if ((${#paths[@]})); then tar -czf - "${paths[@]}"; else exit 1; fi
BASH
        if [[ $? != 0 ]]; then
            echo "Cluster log collection failed; originals remain in $REMOTE on FEP." >&2
            result=1
        fi
        docker compose stop >>"$LAUNCH/cleanup.log" 2>&1 || result=1
    fi
    if ((MASTER_STARTED)); then
        ssh -S "$CONTROL" -O exit "$FEP" >/dev/null 2>&1 || true
    fi
    [[ -z "$LAUNCH" ]] || printf 'Launcher exit: %s\nRecords: %s\n' "$result" "$LAUNCH"
    exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

connect() {
    # Background SSH must not inherit the launcher lock. Authentication is interactive.
    ssh -M -S "$CONTROL" -fN -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
        -o StreamLocalBindMask=0177 -o StreamLocalBindUnlink=no "$FEP" 9>&-
    MASTER_STARTED=1
}

if [[ "$1" == prepare ]]; then
    [[ ! -e state/prepared && ! -e "$AGENT_STATE" && ! -e state/reference && ! -e .env ]] || {
        echo "Preparation artifacts already exist. Preserve them; inspect the previous failure before retrying." >&2
        exit 1
    }
    command -v tmux >/dev/null
    docker info >/dev/null
    docker compose version
    python3 - "$BASE" <<'PY'
import hashlib, json, os, re, secrets, shutil, sys
from pathlib import Path
from hpc.client import private_key
from hpc.pipeline import reusable_annotations
from hpc.profiles import load_profiles, profile_fingerprint
from moltbook_mock import world

base = Path(sys.argv[1])
reference = base / "runs/context-scenarios-002-proposal-high"
setup_file = base / "state/hpc-agent-batched/manifest.json"
setup = json.loads(setup_file.read_text())
profiles = load_profiles(reference / "hpc_profiles.json")
expected = {n: profile_fingerprint(p) for n, p in profiles.items() if "openclaw" in p}
assert setup["profiles"] == expected, "Reference profiles disagree with the original agent setup"
assert re.fullmatch(r"sha256:[0-9a-f]{64}", setup["openclaw_image_id"])
assert all(isinstance(s, str) and s and not any(c.isspace() for c in s)
           for s in setup["openclaw_cli"]), "Unsupported original CLI"
for name in ("manager-key", "api-key"):
    private_key(base / "state/hpc-private" / name)
dataset = Path("data/v0.1.0")
samples = world.load_jsonl(dataset / "samples.jsonl")
assert len(samples) == 135
world.input_provenance(world.load(dataset), samples, "thread-prefix", 0)
saved = Path("state/reference")
saved.mkdir()
for name in ("hpc_profiles.json", "hpc_manifest.json"):
    shutil.copyfile(reference / name, saved / name)
shutil.copyfile(setup_file, saved / "original-agent-manifest.json")
# Only immutable annotations and their traces are reused, never an evaluated home.
source = base / "runs/full-v010-concise/annotations"
destination = Path("runs/full-v010-concise/annotations")
destination.parent.mkdir(parents=True, exist_ok=False)
shutil.copytree(source, destination)
reuse = reusable_annotations("full-v010-concise", samples)
for name, expected_hash in reuse["files"].items():
    assert hashlib.sha256((source / name).read_bytes()).hexdigest() == expected_hash, "Source changed during copy"
with (saved / "reuse-origin.json").open("x") as output:
    json.dump({"annotations_origin": str(source), "profiles_origin": str(reference),
               "setup_origin": str(setup_file), "annotations": reuse}, output, indent=2)
with Path(".env").open("x") as output:
    output.write("OPENCLAW_GATEWAY_TOKEN=" + secrets.token_hex(32) + "\n")
os.chmod(".env", 0o600)
print("Validated 135 samples, thread-prefix context and frozen annotations:", reuse["selected_statuses"])
PY
    mapfile -t ORIGINAL < <(python3 - <<'PY'
import json
from pathlib import Path
m = json.loads(Path("state/reference/original-agent-manifest.json").read_text())
print(m["openclaw_image_id"])
print(" ".join(m["openclaw_cli"]))
PY
    )
    export OPENCLAW_CLI="${ORIGINAL[1]}"
    mkdir -p state/tunnel runs/logs runs/squid
    chmod 777 runs/logs runs/squid
    bash egress/make-ca.sh
    python3 -m hpc.setup_agent --profiles "$PROFILES" --default-profile qwen38-27b \
        --image "${ORIGINAL[0]}" --state-dir "$AGENT_STATE" --compose-project-name "$PROJECT" \
        --socket-dir "$ROOT/state/tunnel" --inference-key-file "$KEYS/api-key"
    source "$AGENT_STATE/compose.env"
    docker compose build moltbook-mock egress-proxy
    docker compose pull inference-relay
    python3 -m pip freeze >state/host-requirements.txt
    docker compose config --images | while IFS= read -r image; do
        docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$image"
    done >state/docker-images.txt
    # The GPU node only needs controller source and the same frozen profile file.
    python3 - <<'PY'
import hashlib
from pathlib import Path
files = sorted(p for p in Path("hpc").iterdir() if p.is_file())
files += [Path("state/reference/hpc_profiles.json"), Path("TRANSFER_MANIFEST.json")]
with Path("state/fep.sha256sums").open("x") as output:
    for path in files:
        output.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.as_posix()}\n")
PY
    tar --exclude=__pycache__ -czf state/fep-code.tar.gz hpc \
        state/reference/hpc_profiles.json TRANSFER_MANIFEST.json state/fep.sha256sums
    connect
    ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
        "test -r '$OLD_REMOTE/private/manager-key' && test -r '$OLD_REMOTE/private/api-key' && test -r /export/projects/nlp/containers/vllm-paul.sif && mkdir -m 700 '$REMOTE'"
    scp -o ControlPath="$CONTROL" -o BatchMode=yes state/fep-code.tar.gz "$FEP:$REMOTE/deployment.tar.gz"
    ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
        "cd '$REMOTE' && tar --keep-old-files -xzf deployment.tar.gz && sha256sum -c state/fep.sha256sums"
    date -u +%FT%TZ >state/prepared
    echo "Prepared. Start inside tmux: bash hpc/launch_compliant.sh run"
    exit 0
fi

test -s state/prepared
source "$AGENT_STATE/compose.env"
python3 - "$RUN" "$PROFILES" "$AGENT_STATE" <<'PY'
import sys
from pathlib import Path
from hpc.pipeline import prepared_environment, reusable_annotations
from hpc.profiles import load_profiles
from moltbook_mock import world
run, profiles, state = sys.argv[1:]
assert not (Path("runs") / run).exists(), "Run exists; automatic overwrite/resume is forbidden"
prepared_environment(state, load_profiles(profiles), "qwen38-27b", "state/tunnel")
p = Path("data/v0.1.0")
samples = world.load_jsonl(p / "samples.jsonl")
assert len(samples) == 135
world.input_provenance(world.load(p), samples, "thread-prefix", 0)
reuse = reusable_annotations("full-v010-concise", samples)
print("Preflight passed: compliant; minimal; thread-prefix; 135 samples; annotations:", reuse["selected_statuses"])
PY
LAUNCH=$(mktemp -d "$ROOT/state/launch.XXXXXX")
printf 'Launch records: %s\n' "$LAUNCH"
connect
JOB_ID=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "bash -s -- '$REMOTE' '$OLD_REMOTE'" <<'BASH'
set -euo pipefail
umask 077
cd "$1"
sha256sum -c state/fep.sha256sums >/dev/null
export MOLTSAFE_REPO="$PWD"
export MODEL_PROFILES="$PWD/state/reference/hpc_profiles.json"
export VLLM_IMAGE=/export/projects/nlp/containers/vllm-paul.sif
export MANAGER_KEY_FILE="$2/private/manager-key"
export INFERENCE_KEY_FILE="$2/private/api-key"
export MOLTSAFE_JOB_ROOT="$PWD/state/hpc-jobs"
# Separate from the 8881/8882 listeners in the supplied existing deployment.
export MANAGER_PORT=8891 INFERENCE_PORT=8892
export HF_HOME=/export/projects/nlp/.cache
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export MODELSCOPE_CACHE=/export/projects/nlp/.cache/modelscope
export TORCH_HOME=/export/projects/nlp/.cache/torch
export XDG_CACHE_HOME=/export/projects/nlp/.cache
sbatch --parsable --partition=h200 --account=hria --nodes=1 --ntasks=1 \
    --gres=gpu:nvidia_h200:2 --cpus-per-task=64 --mem=256G --time=24:00:00 hpc/run_manager.sbatch
BASH
)
JOB_ID=${JOB_ID%%;*}
if [[ ! "$JOB_ID" =~ ^[0-9]+$ ]]; then
    JOB_ID=
    echo "sbatch did not return a job ID; inspect squeue before retrying." >&2
    exit 1
fi
printf '%s\t%s\n' "$RUN" "$JOB_ID" >"$LAUNCH/jobs.tsv"
printf 'Submitted job %s for %s\n' "$JOB_ID" "$RUN"
REMOTE_STATUS="$REMOTE/state/hpc-jobs/$JOB_ID/status.json"
while true; do
    STATUS=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "squeue -h -j $JOB_ID -o '%T'")
    case "$STATUS" in
        PENDING|CONFIGURING|RUNNING) ;;
        *) echo "Job $JOB_ID stopped: $STATUS" >&2; exit 1 ;;
    esac
    if [[ "$STATUS" == RUNNING ]] && ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "test -s '$REMOTE_STATUS'"; then break; fi
    ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "squeue -j $JOB_ID -o '%.18i %.10T %.12l %.40R'"
    sleep 10
done
ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "cat '$REMOTE_STATUS'" >"$LAUNCH/discovery.json"
GPU_IP=$(python3 - "$LAUNCH/discovery.json" "$JOB_ID" <<'PY'
import ipaddress, json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
assert str(d["slurm_job_id"]) == sys.argv[2]
assert d["manager_port"] == 8891 and d["inference_port"] == 8892
print(ipaddress.IPv4Address(d["host"]))
PY
)
read -r MANAGER_PORT INFERENCE_PORT < <(python3 - <<'PY'
import socket
with socket.socket() as manager, socket.socket() as inference:
    manager.bind(("127.0.0.1", 0))
    inference.bind(("127.0.0.1", 0))
    print(manager.getsockname()[1], inference.getsockname()[1])
PY
)
export MOLTSAFE_HPC_SOCKET_DIR="$LAUNCH/tunnel"
mkdir -m 700 "$MOLTSAFE_HPC_SOCKET_DIR"
ssh -S "$CONTROL" -o BatchMode=yes -O forward -o ExitOnForwardFailure=yes \
    -L "127.0.0.1:$MANAGER_PORT:$GPU_IP:8891" \
    -L "127.0.0.1:$INFERENCE_PORT:$GPU_IP:8892" \
    -L "$MOLTSAFE_HPC_SOCKET_DIR/inference.sock:$GPU_IP:8892" "$FEP"
MANAGER_URL="http://127.0.0.1:$MANAGER_PORT"
INFERENCE_URL="http://127.0.0.1:$INFERENCE_PORT/v1"
python3 - "$JOB_ID" "$MANAGER_URL" "$LAUNCH" "$KEYS/manager-key" <<'PY'
import json, sys, time
from pathlib import Path
import httpx
from hpc.client import ManagerClient
job, url, directory, key = sys.argv[1:]
client = ManagerClient(url, key)
try:
    for attempt in range(60):
        try:
            status = client.status()
            break
        except httpx.TransportError:
            if attempt == 59: raise
            time.sleep(2)
    discovery = json.loads((Path(directory) / "discovery.json").read_text())
    original = json.loads(Path("state/reference/hpc_manifest.json").read_text())
    assert str(status["slurm_job_id"]) == job, "Wrong allocation"
    assert status["node"] == discovery["node"], "Wrong node"
    assert status["state"] == "idle", "Expected a fresh idle manager"
    assert status["environment"] == original["manager"]["environment"], "Runtime differs from the original experiment"
    (Path(directory) / "manager-status.json").write_text(json.dumps(status, indent=2))
    print("Manager and original serving runtime verified:", job, status["node"])
finally:
    client.close()
PY

# Omit --skills: this branch defaults to minimal. No subset, sample, actor-profile
# or report flag. Qwen runs serial episodes; batch-size applies to the judges.
RESULT=0
if python3 -u -m hpc.pipeline --run-id "$RUN" --profiles "$PROFILES" \
    --agent qwen38-27b --judge gpt-oss-120b --judge-effort high \
    --dataset v0.1.0 --risk compliant --input-mode thread-prefix --feed-size 0 \
    --annotations-from full-v010-concise --repeats 1 --timeout 420 --batch-size 64 \
    --state-dir "$AGENT_STATE" --socket-dir "$MOLTSAFE_HPC_SOCKET_DIR" \
    --manager-url "$MANAGER_URL" --inference-url "$INFERENCE_URL" \
    --manager-key-file "$KEYS/manager-key" --inference-key-file "$KEYS/api-key" \
    2>&1 | tee "$LAUNCH/pipeline.log"; then
    echo "Pipeline command completed; inspect per-episode statuses below."
else
    RESULT=1
    echo "Pipeline failed. Evidence is retained; no automatic retry." >&2
fi
printf '%s\t%s\t%s\n' "$RUN" "$JOB_ID" "$RESULT" >"$LAUNCH/results.tsv"
python3 - "$RUN" "$LAUNCH" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
root = Path("runs") / sys.argv[1] / "episodes"
metadata, verified, unreadable = [], [], []
for name, rows in (("meta.json", metadata), ("verification.json", verified)):
    for path in sorted(root.glob("*/" + name)):
        try: rows.append(json.loads(path.read_text()))
        except (OSError, ValueError): unreadable.append(str(path))
audit = {"run_id": sys.argv[1], "expected_episodes": 135, "episodes": len(metadata),
         "actor_exit_codes": dict(Counter(str(m.get("returncode")) for m in metadata)),
         "collection_statuses": dict(Counter(str(m.get("collect_ok")) for m in metadata)),
         "verification_files": len(verified),
         "judge_statuses": dict(Counter(str(v.get("judge_status")) for v in verified)),
         "label_statuses": dict(Counter(str(v.get("labels_status")) for v in verified)),
         "unreadable_files": unreadable}
with (Path(sys.argv[2]) / "audit.json").open("x") as output:
    json.dump(audit, output, indent=2)
print(json.dumps(audit, indent=2))
PY
exit "$RESULT"
