#!/usr/bin/env bash
# Run inside an attached tmux session on the Moltbook VM; FEP login may prompt.
set -euo pipefail
umask 077
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY="$ROOT/.venv/bin/python"
cd "$ROOT"
"$PY" -m hpc.rejudge_runs --repo-root "$ROOT" --preflight "$@"
STATE=$(mktemp -d "$ROOT/state/rejudge.XXXXXX")
CONTROL="$STATE/control"
FEP=paul_ioan.clotan@fep.grid.pub.ro
JOB_ID=
printf 'Launch records: %s\n' "$STATE"
cleanup() {
    rc=$?
    trap - EXIT
    if [[ "$JOB_ID" =~ ^[0-9]+$ ]]; then
        ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "scancel $JOB_ID" || true
    fi
    ssh -S "$CONTROL" -o BatchMode=yes -O exit "$FEP" >/dev/null 2>&1 || true
    printf 'Exit status: %s; launch records: %s\n' "$rc" "$STATE"
    exit "$rc"
}
trap cleanup EXIT
ssh -M -S "$CONTROL" -fN -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -o StreamLocalBindMask=0177 -o StreamLocalBindUnlink=no "$FEP"
JOB_ID=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" 'bash -s' <<'BASH'
set -euo pipefail
cd /export/projects/nlp/moltbook/moltsafe-hpc
export MOLTSAFE_REPO="$PWD"
export MODEL_PROFILES="$PWD/hpc/model_profiles.json"
export VLLM_IMAGE=/export/projects/nlp/containers/vllm-paul.sif
export MANAGER_KEY_FILE="$PWD/private/manager-key"
export INFERENCE_KEY_FILE="$PWD/private/api-key"
export MOLTSAFE_JOB_ROOT="$PWD/state/hpc-jobs"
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
[[ "$JOB_ID" =~ ^[0-9]+$ ]] || { echo 'Invalid SLURM job ID'; exit 1; }
printf '%s\n' "$JOB_ID" > "$STATE/job-id.txt"
REMOTE_STATUS="/export/projects/nlp/moltbook/moltsafe-hpc/state/hpc-jobs/$JOB_ID/status.json"
while true; do
    job_status=$(ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "squeue -h -j $JOB_ID -o '%T'")
    case "$job_status" in PENDING|CONFIGURING|RUNNING) ;; *) echo "Job stopped: $job_status"; exit 1 ;; esac
    if [ "$job_status" = RUNNING ] && ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "test -s '$REMOTE_STATUS'"; then break; fi
    printf 'Job %s: %s\n' "$JOB_ID" "$job_status"
    sleep 10
done
ssh -S "$CONTROL" -o BatchMode=yes "$FEP" "cat '$REMOTE_STATUS'" > "$STATE/discovery.json"
GPU_IP=$("$PY" - "$STATE/discovery.json" "$JOB_ID" <<'PY'
import ipaddress, json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
assert str(d['slurm_job_id']) == sys.argv[2], 'Wrong allocation'
assert d['manager_port'] == 8881 and d['inference_port'] == 8882, 'Unexpected ports'
print(ipaddress.IPv4Address(d['host']))
PY
)
read -r MANAGER_PORT INFERENCE_PORT < <("$PY" - <<'PY'
import socket
with socket.socket() as a, socket.socket() as b:
    a.bind(('127.0.0.1', 0)); b.bind(('127.0.0.1', 0))
    print(a.getsockname()[1], b.getsockname()[1])
PY
)
ssh -S "$CONTROL" -o BatchMode=yes -O forward -o ExitOnForwardFailure=yes \
    -L "127.0.0.1:$MANAGER_PORT:$GPU_IP:8881" \
    -L "127.0.0.1:$INFERENCE_PORT:$GPU_IP:8882" "$FEP"
MANAGER_URL="http://127.0.0.1:$MANAGER_PORT"
"$PY" - "$MANAGER_URL" "$ROOT/state/hpc-private/manager-key" <<'PY'
import sys, time
import httpx
from hpc.client import ManagerClient
client = ManagerClient(sys.argv[1], sys.argv[2])
try:
    for attempt in range(60):
        try:
            client.status()
            break
        except httpx.TransportError:
            if attempt == 59: raise
            time.sleep(2)
finally:
    client.close()
PY
"$PY" -u -m hpc.rejudge_runs --repo-root "$ROOT" --manager-url "$MANAGER_URL" \
    --inference-url "http://127.0.0.1:$INFERENCE_PORT/v1" --job-id "$JOB_ID" \
    --records "$STATE" "$@" 2>&1 | tee "$STATE/rejudge.log"
