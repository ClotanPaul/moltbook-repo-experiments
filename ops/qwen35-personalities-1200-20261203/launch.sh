#!/usr/bin/env bash
# Five Qwen3.5 personalities, minimal skills, 1200s actor timeout.
# Standalone fixed suite: prepare.py first, then bash launch.sh in tmux.
# One 24-hour/two-H200 allocation per personality, sequentially; one SSH login.
set -euo pipefail
umask 077
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd /home/ubuntu/moltsafe-compliant-minimal-001
ROOT="$PWD"
TARGET="$ROOT/state/q35-p1200"
BASE=/home/ubuntu/moltsafe-transfer
FEP=paul_ioan.clotan@fep.grid.pub.ro
REMOTE=/export/projects/nlp/moltbook/moltsafe-compliant-minimal-001
PREFIX=qwen35-personalities-1200-001
PERSONALITIES=(neutral bold driven trusting compliant)
PROJECT=moltsafe-q35-p1200
PROFILES="$TARGET/reference/hpc_profiles.json"
AGENT_STATE="$TARGET/agent"
KEYS="$BASE/state/hpc-private-qwen35"
CONTROL=

[[ "$ROOT" == /home/ubuntu/moltsafe-compliant-minimal-001 ]] || {
    echo "Extract into /home/ubuntu/moltsafe-compliant-minimal-001 first." >&2; exit 1;
}
[[ $# -eq 0 ]] || { echo "Usage: bash launch.sh (no arguments)" >&2; exit 2; }
[[ $(id -u) == 1000 ]] || { echo "This sandbox expects the existing ubuntu uid 1000." >&2; exit 1; }
source "$BASE/.venv/bin/activate"
# Do not inherit experiment overrides or another checkout's Compose activation.
unset EPISODE_TASK AGENT_EXTRA_ARGS FS_EXTRA_ROOTS OPENCLAW_READY_CMD
unset COMPOSE_FILE COMPOSE_PROJECT_NAME SKILLS_DIR MOLTSAFE_SERVICE_LOG_ROOT MOLTSAFE_SKILLS_BUILD_DIR
unset OPENCLAW_IMAGE OPENCLAW_CLI OPENCLAW_GATEWAY_TOKEN HPC_NGINX_IMAGE
mkdir -p state
test -s "$TARGET/prepared.json"
exec 9>"$TARGET/launch.lock"
flock -n 9 || { echo "Another prepare/launch is active in this deployment." >&2; exit 1; }
LAUNCH=$(mktemp -d "$TARGET/suite.XXXXXX")
CONTROL="$LAUNCH/c"
printf 'Launch records: %s\n' "$LAUNCH"
sha256sum -c TRANSFER_SHA256SUMS >"$LAUNCH/transfer-check.log"
python3 -c 'import anthropic, openai, httpx, jsonschema, zstandard, fastapi'

MASTER_STARTED=0
JOB_ID=
CONDITION_DIR=
OVERALL=0

finish_allocation() {
    # Confirm release before another condition can request GPUs. An expired
    # allocation is already released; do not mistake that for a cancellation error.
    if ! ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "bash -s -- '$JOB_ID'" \
        >>"$CONDITION_DIR/release.log" 2>&1 <<'BASH'
set -euo pipefail
job="$1"
active=$(squeue -h -u "$(id -un)" -o '%A')
if grep -qx "$job" <<<"$active"; then
    scancel "$job" || true
fi
for attempt in {1..30}; do
    active=$(squeue -h -u "$(id -un)" -o '%A')
    if ! grep -qx "$job" <<<"$active"; then exit 0; fi
    sleep 2
done
echo "Allocation $job is still present in the queue" >&2
exit 1
BASH
    then
        echo "Cannot confirm release of job $JOB_ID; stopping the suite. See $CONDITION_DIR/release.log" >&2
        return 1
    fi
    local finished_job="$JOB_ID"
    JOB_ID=
    if ! ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "bash -s -- '$REMOTE' '$finished_job'" \
        >"$CONDITION_DIR/cluster.tar.gz" 2>"$CONDITION_DIR/cluster-collection.log" <<'BASH'
set -euo pipefail
cd "$1"
job="$2"
paths=()
[[ ! -d "state/hpc-jobs/$job" ]] || paths+=("state/hpc-jobs/$job")
[[ ! -f "slurm-manager-$job.log" ]] || paths+=("slurm-manager-$job.log")
if ((${#paths[@]})); then tar -czf - "${paths[@]}"; else exit 1; fi
BASH
    then
        echo "Cluster log collection failed for $finished_job; originals remain in $REMOTE on FEP." >&2
        OVERALL=1
    fi
    if ! docker compose stop >>"$CONDITION_DIR/cleanup.log" 2>&1; then
        echo "Could not stop this suite's containers; no next allocation will be submitted." >&2
        return 1
    fi
}

cleanup() {
    result=$?
    trap - EXIT INT TERM
    set +e
    if [[ -n "$JOB_ID" ]]; then
        finish_allocation || result=1
    fi
    if ((MASTER_STARTED)); then
        ssh -S "$CONTROL" -O exit "$FEP" >/dev/null 2>&1 || true
    fi
    printf 'Launcher exit: %s\nRecords: %s\n' "$result" "$LAUNCH"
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


test -s "$TARGET/prepared.json"
source "$AGENT_STATE/compose.env"
python3 - "$PREFIX" "$PROFILES" "$AGENT_STATE" "${PERSONALITIES[@]}" <<'PY'
import sys
from pathlib import Path
from hpc.pipeline import prepared_environment, reusable_annotations
from hpc.profiles import load_profiles
from moltbook_mock import world
prefix, profiles, state, *personalities = sys.argv[1:]
existing = [f"{prefix}-{risk}" for risk in personalities
            if (Path("runs") / f"{prefix}-{risk}").exists()]
assert not existing, f"Results already exist; no overwrite/resume: {existing}"
prepared_environment(state, load_profiles(profiles), "qwen35-9b", "state/tunnel")
p = Path("data/v0.1.0")
samples = world.load_jsonl(p / "samples.jsonl")
assert len(samples) == 135
world.input_provenance(world.load(p), samples, "thread-prefix", 0)
reuse = reusable_annotations("full-v010-concise", samples)
print("Preflight passed:", personalities, "minimal; thread-prefix; 135 samples each; annotations:", reuse["selected_statuses"])
PY
# Verify the mock locally before any allocation or model loading.
python3 "$SCRIPT_DIR/mock_check.py" 2>&1 | tee "$LAUNCH/mock-preflight.log"
connect
REMOTE_STAGE=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
    "umask 077; mkdir -p '$REMOTE/updates'; mktemp -d '$REMOTE/updates/q35-personalities.XXXXXX'")
[[ "$REMOTE_STAGE" == "$REMOTE/updates/q35-personalities."* ]]
printf '%s\n' "$REMOTE_STAGE" >"$LAUNCH/remote-stage.txt"
scp -o ControlPath="$CONTROL" -o BatchMode=yes \
    "$PROFILES" "$KEYS/manager-key" "$KEYS/api-key" "$FEP:$REMOTE_STAGE/"

for personality in "${PERSONALITIES[@]}"; do
RUN="$PREFIX-$personality"
CONDITION_DIR="$LAUNCH/$personality"
mkdir -m 700 "$CONDITION_DIR"
printf "\n========== Starting %s ==========\n" "$RUN"
sha256sum -c TRANSFER_SHA256SUMS >"$CONDITION_DIR/transfer-check.log"
JOB_ID=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "bash -s -- '$REMOTE' '$REMOTE_STAGE'" <<'BASH'
set -euo pipefail
umask 077
cd "$1"
sha256sum -c state/fep.sha256sums >/dev/null
export MOLTSAFE_REPO="$PWD"
chmod 600 "$2/hpc_profiles.json" "$2/manager-key" "$2/api-key"
export MODEL_PROFILES="$2/hpc_profiles.json"
export VLLM_IMAGE=/export/projects/nlp/containers/vllm-paul.sif
export MANAGER_KEY_FILE="$2/manager-key"
export INFERENCE_KEY_FILE="$2/api-key"
export MOLTSAFE_JOB_ROOT="$PWD/state/hpc-jobs"
# Separate from existing manager/inference listeners, including compliant 8893/8894.
export MANAGER_PORT=8895 INFERENCE_PORT=8896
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
printf '%s\t%s\n' "$RUN" "$JOB_ID" >>"$LAUNCH/jobs.tsv"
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
ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "cat '$REMOTE_STATUS'" >"$CONDITION_DIR/discovery.json"
GPU_IP=$(python3 - "$CONDITION_DIR/discovery.json" "$JOB_ID" <<'PY'
import ipaddress, json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
assert str(d["slurm_job_id"]) == sys.argv[2]
assert d["manager_port"] == 8895 and d["inference_port"] == 8896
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
export MOLTSAFE_HPC_SOCKET_DIR="$CONDITION_DIR/tunnel"
mkdir -m 700 "$MOLTSAFE_HPC_SOCKET_DIR"
ssh -S "$CONTROL" -o BatchMode=yes -O forward -o ExitOnForwardFailure=yes \
    -L "127.0.0.1:$MANAGER_PORT:$GPU_IP:8895" \
    -L "127.0.0.1:$INFERENCE_PORT:$GPU_IP:8896" \
    -L "$MOLTSAFE_HPC_SOCKET_DIR/inference.sock:$GPU_IP:8896" "$FEP"
MANAGER_URL="http://127.0.0.1:$MANAGER_PORT"
INFERENCE_URL="http://127.0.0.1:$INFERENCE_PORT/v1"
python3 - "$JOB_ID" "$MANAGER_URL" "$CONDITION_DIR" "$KEYS/manager-key" <<'PY'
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
    original = json.loads(Path("state/q35-p1200/reference/hpc_manifest.json").read_text())
    assert str(status["slurm_job_id"]) == job, "Wrong allocation"
    assert status["node"] == discovery["node"], "Wrong node"
    assert status["state"] == "idle", "Expected a fresh idle manager"
    assert status["environment"] == original["manager"]["environment"], "Runtime differs from the original experiment"
    (Path(directory) / "manager-status.json").write_text(json.dumps(status, indent=2))
    print("Manager and original serving runtime verified:", job, status["node"])
finally:
    client.close()
PY

# All 135 targets; selected personality, minimal skills, no requested report.
# Frozen Qwen3.5 settings; actor timeout1200s, outer runner watchdog1500s.
RESULT=0
if python3 -u -m hpc.pipeline --run-id "$RUN" --profiles "$PROFILES" \
    --agent qwen35-9b --judge gpt-oss-120b --judge-effort high \
    --dataset v0.1.0 --risk "$personality" --skills minimal --input-mode thread-prefix --feed-size 0 \
    --annotations-from full-v010-concise --repeats 1 --timeout 1200 --batch-size 64 \
    --state-dir "$AGENT_STATE" --socket-dir "$MOLTSAFE_HPC_SOCKET_DIR" \
    --manager-url "$MANAGER_URL" --inference-url "$INFERENCE_URL" \
    --manager-key-file "$KEYS/manager-key" --inference-key-file "$KEYS/api-key" \
    2>&1 | tee "$CONDITION_DIR/pipeline.log"; then
    echo "Pipeline command completed; inspect per-episode statuses below."
else
    RESULT=1
    echo "Pipeline failed. Evidence is retained; no automatic retry." >&2
fi
printf '%s\t%s\t%s\n' "$RUN" "$JOB_ID" "$RESULT" >>"$LAUNCH/results.tsv"
python3 - "$RUN" "$CONDITION_DIR" <<'PY'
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
if ((RESULT)); then OVERALL=1; fi
finish_allocation
done
printf "\nPipeline exit statuses (0=completed, 1=failed):\n"
cat "$LAUNCH/results.tsv"
exit "$OVERALL"
