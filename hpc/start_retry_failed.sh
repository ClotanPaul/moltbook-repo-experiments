#!/usr/bin/env bash
# Adapted from state/parallel-working-launch-20261130/launch.sh.
# Retry existing Qwen3.5 failures: one two-H200/24-hour allocation per selected run.
# Original launcher SHA-256: 90b60526851d48c2694135cd9486b5687559d423ffb5fa08366c6aa5069ac6b6
set -Eeuo pipefail
umask 077
cd /home/ubuntu/moltsafe-transfer
source .venv/bin/activate
fail() { printf '%s\n' "$*" >&2; exit 1; }
trap 'printf "Launcher stopped at line %s. Preserve launch records; any submitted job ID is recorded below state/.\n" "$LINENO" >&2' ERR
[[ $# -le 1 ]] || fail 'Usage: bash hpc/start_retry_failed.sh [RUN_PREFIX]'
PREFIX=${1:-qwen35-9b-001}
[[ "$PREFIX" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail 'Invalid run prefix'
ROLE=qwen35-retry
AGENT=qwen35-9b
AGENT_STATE="$PWD/state/hpc-agent-qwen35"
KEYDIR="$PWD/state/hpc-private-qwen35"
PROJECT=moltsafe-hs-qwen35
CONTROLLER_LOCK=state/hpc-controller.moltsafe-hs-qwen35.lock
REMOTE_MANAGER=8897; REMOTE_INFERENCE=8898
source state/qwen35-launch.env
source "$AGENT_STATE/compose.env"
source state/parallel-working-launch-20261130/common.env
export COMPOSE_PROJECT_NAME="$PROJECT"
unset EPISODE_TASK MOLTSAFE_SERVICE_LOG_ROOT
exec 9>"state/context-suite-launch.qwen35.lock"
flock -n 9 || fail "Another $ROLE suite launcher is active."
exec 8>"$CONTROLLER_LOCK"
flock -n 8 || fail "Another controller is using $PROJECT."
STATE=$(mktemp -d "$PWD/state/retry-q35.XXXXXX")
FEP=paul_ioan.clotan@fep.grid.pub.ro
CONTROL=${MOLTSAFE_LAUNCH_CONTROL:-"$STATE/control"}
printf 'Role: %s\nLaunch records: %s\n' "$ROLE" "$STATE"
exec > >(tee -a "$STATE/launcher.log" 8>&- 9>&-) 2>&1

# Select only existing failed experiments before requesting any GPUs.
python3 - "$PREFIX" "$AGENT_STATE" "$STATE" "$AGENT" "$KEYDIR" <<'PY'
import json, sys
from pathlib import Path
from hpc.client import private_key
from hpc.pipeline import prepared_environment
from hpc.retry_failed import plan_retry, saved_settings, validate_actor_inputs
prefix, agent_state, state, agent, keydir = sys.argv[1:]
for name in ("manager-key", "api-key"):
    private_key(Path(keydir) / name)
sources = sorted(p for p in Path("runs").glob(prefix + "-*") if (p / "hpc_manifest.json").is_file())
if not sources:
    raise SystemExit(f"No saved experiments matching runs/{prefix}-*")
selected, catalog = [], None
for source in sources:
    plan = plan_retry(source)
    saved, profiles, actor_args, _ = saved_settings(source)
    print(f"{source.name}: Stage 2={len(plan['stage2'])}, Stage 3={len(plan['stage3'])}", flush=True)
    (Path(state) / f"{source.name}.plan.json").write_text(json.dumps(plan, indent=2))
    if not plan["stage3"]:
        continue
    if profiles[agent]["model"] != "Qwen/Qwen3.5-9B":
        raise SystemExit(f"{source.name}: expected the original Qwen3.5 model")
    if plan["stage2"]:
        validate_actor_inputs(source, actor_args)
    _, setup = prepared_environment(agent_state, profiles, agent, state)
    settings = saved["settings"]
    if (settings["setup_config_sha256"] != setup["config_sha256"]
            or settings["openclaw_image_id"] != setup["openclaw_image_id"]
            or any(setup.get(k) != v for k, v in settings["setup_identity"].items())):
        raise SystemExit(f"{source.name}: prepared state differs from the original experiment")
    if catalog is not None and profiles != catalog:
        raise SystemExit("Selected runs have different model catalogs; launch them separately by prefix")
    catalog = profiles
    selected.append(source.name)
with (Path(state) / "run-ids.txt").open("x") as output:
    output.writelines(run + "\n" for run in selected)
if selected:
    with (Path(state) / "model_profiles.json").open("x") as output:
        json.dump({"schema_version": 1, "profiles": catalog}, output, indent=2)
print(f"Preflight passed: {len(selected)} experiments require retries.", flush=True)
PY
[[ -s "$STATE/run-ids.txt" ]] || { echo 'No failed cases remain; no allocation requested.'; exit 0; }
mapfile -t RUNS < "$STATE/run-ids.txt"
PROFILES="$STATE/model_profiles.json"
MASTER_STARTED=0
JOB_ID=
OVERALL=0
cleanup() {
    result=$?
    trap - EXIT INT TERM
    set +e
    if [[ -n "$JOB_ID" ]]; then release_owned_job || result=1; fi
    if ((MASTER_STARTED)); then ssh -S "$CONTROL" -O exit "$FEP" >/dev/null 2>&1 || true; fi
    printf 'Launcher exit: %s\nRecords: %s\n' "$result" "$STATE"
    exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# One authenticated SSH connection per launcher, or reuse an explicitly supplied one.
if ! ssh -S "$CONTROL" -O check "$FEP" >/dev/null 2>&1; then
    [[ ! -e "$CONTROL" && ! -L "$CONTROL" ]] || fail 'The SSH control path exists but its master is unavailable; inspect the stale socket.'
    ssh -M -S "$CONTROL" -fN -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
      -o StreamLocalBindMask=0177 -o StreamLocalBindUnlink=no "$FEP" 8>&- 9>&-
    MASTER_STARTED=1
fi
REMOTE_DATA=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" \
  "umask 077; mkdir -p /export/projects/nlp/moltbook/moltsafe-hpc/updates; mktemp -d /export/projects/nlp/moltbook/moltsafe-hpc/updates/working-$ROLE.XXXXXX")
scp -o ControlPath="$CONTROL" -o BatchMode=yes "$STATE/model_profiles.json" "$KEYDIR/manager-key" "$KEYDIR/api-key" "$FEP:$REMOTE_DATA/"
printf '%s\n' "$REMOTE_DATA" > "$STATE/remote-data.txt"
PROFILES="$STATE/model_profiles.json"
flock -u 8
exec 8>&-

release_owned_job() {
    # A successful full queue read is required before deciding this job has ended.
    ssh -S "$CONTROL" -o BatchMode=yes "$FEP" bash -s -- "$JOB_ID" <<'BASH'
set -euo pipefail
job=$1
queue=$(squeue -h -u "$USER" -o '%i')
if awk -v job="$job" '$1 == job { found=1 } END { exit !found }' <<< "$queue"; then scancel "$job"; fi
for attempt in {1..30}; do
    queue=$(squeue -h -u "$USER" -o '%i')
    if ! awk -v job="$job" '$1 == job { found=1 } END { exit !found }' <<< "$queue"; then exit 0; fi
    sleep 2
done
echo "Cannot confirm release of allocation $job" >&2
exit 1
BASH
}

for RUN in "${RUNS[@]}"; do
    REFERENCE="$PWD/runs/$RUN/hpc_manifest.json"
    exec 8>"$CONTROLLER_LOCK"
    flock -n 8 || fail "Another controller is using $PROJECT."
    printf '\n========== Starting %s (%s) ==========\n' "$RUN" "$AGENT"
    JOB_ID=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" bash -s -- \
      "$REMOTE_DATA" "$ROLE" "$REMOTE_MANAGER" "$REMOTE_INFERENCE" "$RUN" <<'BASH'
set -euo pipefail
umask 077
cd /export/projects/nlp/moltbook/moltsafe-hpc
existing=$(squeue -h -u "$USER" -n "moltsafe-working-$2" -o '%i')
[[ -z "$existing" ]] || { printf 'A job for this launcher role is already active: %s\n' "$existing" >&2; exit 1; }
export MOLTSAFE_REPO="$PWD" MODEL_PROFILES="$1/model_profiles.json"
export MANAGER_KEY_FILE="$1/manager-key" INFERENCE_KEY_FILE="$1/api-key"
chmod 600 "$MANAGER_KEY_FILE" "$INFERENCE_KEY_FILE"
export VLLM_IMAGE=/export/projects/nlp/containers/vllm-paul.sif
export MOLTSAFE_JOB_ROOT="$PWD/state/hpc-jobs-working-$2" MANAGER_PORT="$3" INFERENCE_PORT="$4"
export HF_HOME=/export/projects/nlp/.cache HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export MODELSCOPE_CACHE=/export/projects/nlp/.cache/modelscope TORCH_HOME=/export/projects/nlp/.cache/torch
export XDG_CACHE_HOME=/export/projects/nlp/.cache
job=$(sbatch --parsable --job-name="moltsafe-working-$2" --partition=h200 --account=hria \
  --nodes=1 --ntasks=1 --gres=gpu:nvidia_h200:2 --cpus-per-task=64 --mem=256G \
  --time=24:00:00 hpc/run_manager.sbatch)
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf '%s\t%s\n' "$5" "$job" >> "$1/jobs.tsv"
printf '%s\n' "$job"
BASH
)
    [[ "$JOB_ID" =~ ^[0-9]+$ ]] || fail 'No numeric job ID; inspect the remote launch records before retrying.'
    printf '%s\t%s\n' "$RUN" "$JOB_ID" >> "$STATE/jobs.tsv"
    printf 'Submitted job %s for %s (maximum 24 hours)\n' "$JOB_ID" "$RUN"
    JOB_STATE_DIR="$STATE/$JOB_ID"
    mkdir -m 700 "$JOB_STATE_DIR"
    REMOTE_STATUS="/export/projects/nlp/moltbook/moltsafe-hpc/state/hpc-jobs-working-$ROLE/$JOB_ID/status.json"
    while true; do
        JOB_STATUS=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "squeue -h -j $JOB_ID -o '%T'")
        case "$JOB_STATUS" in PENDING|CONFIGURING|RUNNING) ;; *) fail "Job $JOB_ID stopped: $JOB_STATUS" ;; esac
        if [[ "$JOB_STATUS" = RUNNING ]] && ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "test -s '$REMOTE_STATUS'"; then break; fi
        ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "squeue -j $JOB_ID -o '%.18i %.10T %.12l %.40R'"
        sleep 10
    done
    ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "cat '$REMOTE_STATUS'" > "$JOB_STATE_DIR/discovery.json"
    GPU_IP=$(python3 - "$JOB_STATE_DIR/discovery.json" "$JOB_ID" "$REMOTE_MANAGER" "$REMOTE_INFERENCE" <<'PY'
import ipaddress, json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
assert str(d["slurm_job_id"]) == sys.argv[2], "Wrong allocation"
assert (d["manager_port"], d["inference_port"]) == tuple(map(int, sys.argv[3:]))
print(ipaddress.IPv4Address(d["host"]))
PY
)
    python3 - <<'PY' > "$JOB_STATE_DIR/ports.txt"
import socket
with socket.socket() as manager, socket.socket() as inference:
    manager.bind(("127.0.0.1", 0)); inference.bind(("127.0.0.1", 0))
    print(manager.getsockname()[1], inference.getsockname()[1])
PY
    read -r MANAGER_PORT INFERENCE_PORT < "$JOB_STATE_DIR/ports.txt"
    export MOLTSAFE_HPC_SOCKET_DIR="$JOB_STATE_DIR/tunnel"
    mkdir -m 700 "$MOLTSAFE_HPC_SOCKET_DIR"
    FORWARDS=(-L "127.0.0.1:$MANAGER_PORT:$GPU_IP:$REMOTE_MANAGER"
      -L "127.0.0.1:$INFERENCE_PORT:$GPU_IP:$REMOTE_INFERENCE"
      -L "$MOLTSAFE_HPC_SOCKET_DIR/inference.sock:$GPU_IP:$REMOTE_INFERENCE")
    ssh -S "$CONTROL" -o BatchMode=yes -O forward -o ExitOnForwardFailure=yes "${FORWARDS[@]}" "$FEP"
    MANAGER_URL="http://127.0.0.1:$MANAGER_PORT"
    INFERENCE_URL="http://127.0.0.1:$INFERENCE_PORT/v1"
    python3 - "$JOB_ID" "$MANAGER_URL" "$JOB_STATE_DIR" "$KEYDIR" "$PROFILES" "$REFERENCE" "$ROLE" <<'PY'
import json, sys, time
from pathlib import Path
import httpx
from hpc.client import ManagerClient
from hpc.profiles import load_profiles, profile_fingerprint, served_model_name
job, url, directory, keys, profiles_path, reference, role = sys.argv[1:]
client = ManagerClient(url, Path(keys) / "manager-key")
try:
    for attempt in range(60):
        try:
            status = client.status(); break
        except httpx.TransportError:
            if attempt == 59: raise
            time.sleep(2)
    discovery = json.loads((Path(directory) / "discovery.json").read_text())
    original = json.loads(Path(reference).read_text())["manager"]["environment"]
    assert str(status["slurm_job_id"]) == job and status["node"] == discovery["node"]
    assert status["state"] in ("idle", "ready"), status["state"]
    assert status["environment"]["visible_cuda_devices"] == 2, "Expected two allocated GPUs"
    current = dict(status["environment"])
    assert current == original, "Runtime differs from the original experiment"
    profiles = load_profiles(profiles_path)
    expected = {name: (profile_fingerprint(p), served_model_name(name, p)) for name, p in profiles.items()}
    configured = client.request("GET", "/admin/profiles")["profiles"]
    actual = {p["name"]: (p["profile_fingerprint"], p["served_model_name"]) for p in configured}
    assert actual == expected and len(actual) == len(configured), "Cluster model profiles differ"
    (Path(directory) / "manager-status.json").write_text(json.dumps(status, indent=2))
    print("Manager, two GPUs, runtime and model profiles verified:", job, status["node"])
finally:
    client.close()
PY
    flock -u 8
    exec 8>&-
    if python3 -u -m hpc.pipeline --run-id "$RUN" --retry failed --timeout 1200 \
      --state-dir "$AGENT_STATE" --socket-dir "$MOLTSAFE_HPC_SOCKET_DIR" \
      --manager-url "$MANAGER_URL" --inference-url "$INFERENCE_URL" \
      --manager-key-file "$KEYDIR/manager-key" --inference-key-file "$KEYDIR/api-key" \
      2>&1 | tee "$JOB_STATE_DIR/pipeline.log"; then
        RESULT=pipeline_completed
    else
        RESULT=pipeline_failed
        OVERALL=1
        printf 'Failure recorded for %s; continuing with the next condition.\n' "$RUN"
    fi
    printf '%s\t%s\t%s\n' "$RUN" "$JOB_ID" "$RESULT" >> "$STATE/results.tsv"
    # Release only this condition's recorded allocation; wait before submitting the next.
    release_owned_job
    JOB_ID=
    ssh -S "$CONTROL" -o BatchMode=yes -O cancel "${FORWARDS[@]}" "$FEP"
done
printf '\n========== Retry controller exit statuses ==========\n'
cat "$STATE/results.tsv"
echo 'Inspect stage2_retried/*/result.json and stage3_retried/*/result.json for recovered/unresolved counts.'
echo 'A completed controller pass does not imply every episode recovered.'
exit "$OVERALL"
