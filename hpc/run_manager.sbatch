#!/bin/bash
# CPU and RAM limits MUST be supplied to sbatch for the full run.
# See hpc/README.md before submitting. This script never requests replacement jobs.
#SBATCH --job-name=moltsafe-model-manager
#SBATCH --partition=h200
#SBATCH --account=hria
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h200:2
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-manager-%j.log

set -euo pipefail
umask 077

: "${SLURM_JOB_ID:?Submit this script with sbatch}"
: "${CUDA_VISIBLE_DEVICES:?SLURM must assign GPUs; supply the verified --gres requirement}"
if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == "NoDevFiles" ]]; then
    printf '%s\n' 'No SLURM-assigned CUDA devices; refusing to start.' >&2
    exit 1
fi

# sbatch copies its script, so its temporary script path is not the repository.
# Submit from the repository root, or set MOLTSAFE_REPO explicitly.
repo="${MOLTSAFE_REPO:-$SLURM_SUBMIT_DIR}"
image="${VLLM_IMAGE:-/export/projects/nlp/containers/vllm-paul.sif}"
profiles="${MODEL_PROFILES:-$repo/hpc/model_profiles.json}"
manager_key="${MANAGER_KEY_FILE:-$HOME/.config/vllm/manager-key}"
inference_key="${INFERENCE_KEY_FILE:-$HOME/.config/vllm/api-key}"
interface="${MODEL_INTERFACE:-bond0.33}"
manager_port="${MANAGER_PORT:-8881}"
inference_port="${INFERENCE_PORT:-8882}"
job_root="${MOLTSAFE_JOB_ROOT:-$repo/state/hpc-jobs}"
run_dir="$job_root/$SLURM_JOB_ID"

[[ -f "$repo/hpc/server_manager.py" && -f "$profiles" && -f "$image" ]] || {
    printf '%s\n' 'Repository, profiles, or Apptainer image is missing.' >&2
    exit 1
}
node_ip="$(ip -4 -o addr show dev "$interface" scope global | awk '{split($4, a, "/"); print a[1]}')"
if [[ -z "$node_ip" || "$node_ip" == *$'\n'* ]]; then
    printf '%s\n' 'Expected exactly one reachable IPv4 address on the selected interface.' >&2
    exit 1
fi

mkdir -p "$job_root"
mkdir "$run_dir" # Refuse to overwrite another run, including an unexpected requeue.

export HF_HOME="/export/projects/nlp/.cache"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export MODELSCOPE_CACHE="/export/projects/nlp/.cache/modelscope"
export TORCH_HOME="/export/projects/nlp/.cache/torch"
export XDG_CACHE_HOME="/export/projects/nlp/.cache"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_PYTHONUNBUFFERED=1
image_hash="$(sha256sum -- "$image")"
export APPTAINERENV_MOLTSAFE_SIF_SHA256="${image_hash%% *}"
for name in HF_HOME HF_TOKEN_PATH MODELSCOPE_CACHE TORCH_HOME XDG_CACHE_HOME; do
    export "APPTAINERENV_$name=${!name}"
done

container=(apptainer exec --cleanenv --nv
    -B /export/projects/nlp:/export/projects/nlp -B "$HOME:$HOME"
    --pwd "$repo" "$image")

# Parse every launch command with the installed vLLM parser and import the
# selected parser classes. Check assigned GPU count, not model memory capacity.
# This loads no weights and never installs or upgrades packages.
"${container[@]}" python3 -m hpc.server_manager --profiles "$profiles" \
    --check-environment --check-gpus > "$run_dir/environment.json"

python3 - "$run_dir/status.json" "$SLURM_JOB_ID" "$node_ip" "$manager_port" "$inference_port" "$image" <<'PY'
import json
import socket
import sys
path, job_id, host, manager_port, inference_port, image = sys.argv[1:]
with open(path, "x", encoding="utf-8") as destination:
    json.dump({"slurm_job_id": job_id, "node": socket.gethostname(), "host": host,
               "manager_port": int(manager_port), "inference_port": int(inference_port),
               "image": image}, destination, indent=2)
    destination.write("\n")
PY
printf 'Allocation discovery: %s/status.json\n' "$run_dir"

# Replacing the batch shell is fine: the Python manager remains the persistent
# workload. Only it starts/stops vLLM; a switch never ends this allocation.
exec "${container[@]}" python3 -m hpc.server_manager \
    --profiles "$profiles" --host "$node_ip" \
    --port "$manager_port" --inference-port "$inference_port" \
    --manager-key-file "$manager_key" --inference-key-file "$inference_key" \
    --environment-file "$run_dir/environment.json" \
    --log-dir "$run_dir" --load-timeout "${MODEL_LOAD_TIMEOUT:-1800}" \
    --stop-timeout "${MODEL_STOP_TIMEOUT:-30}"
