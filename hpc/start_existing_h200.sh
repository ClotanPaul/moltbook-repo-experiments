#!/usr/bin/env bash
# Run with bash, not source. Uses an existing allocation; never submits or cancels one.
set -Eeuo pipefail
umask 077
trap 'printf "Launch stopped at line %s; the existing allocation was not cancelled.\n" "$LINENO" >&2' ERR

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || [[ ! "$1" =~ ^[0-9]+$ ]]; then
    printf 'Usage: bash hpc/start_existing_h200.sh JOB_ID [RUN_PREFIX]\n' >&2
    exit 2
fi
job_id=$1
run_prefix=${2:-context-scenarios-002}
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir/.."
repo=$PWD
fep=paul_ioan.clotan@fep.grid.pub.ro

source .venv/bin/activate
source state/hpc-agent-batched/compose.env
unset EPISODE_TASK
mkdir -p state
exec 9>state/context-suite-launch.lock
flock -n 9

# Hold the controller lock during checks/build, then release it before the controller starts.
exec 8>state/hpc-controller.lock
flock -n 8

for name in input_threads.jsonl input_threads.manifest.json feed_pool.jsonl; do
    incoming="updates/context-scenarios-001/$name"
    destination="data/v0.1.0/$name"
    if [ -f "$incoming" ]; then
        if [ -e "$destination" ]; then
            cmp "$incoming" "$destination"
        else
            cp "$incoming" "$destination"
        fi
    fi
done

python3 -B - "$run_prefix" <<'PY'
import sys
from pathlib import Path
from hpc.client import private_key
from hpc.pipeline import prepared_environment, reusable_annotations
from hpc.profiles import load_profiles
from hpc.run_context_scenarios import build_commands, validate_execution
from moltbook_mock import world
from moltsafe.actor_profile import load_actor_profile
from runner.run_episodes import risk_profile_hash

root = Path.cwd()
validate_execution(build_commands(sys.argv[1], 'full-v010-concise', sys.executable))
samples = world.load_jsonl(root / 'data/v0.1.0/samples.jsonl')
assert len(samples) == 135, f'Expected 135 targets, found {len(samples)}'
available = world.load(root / 'data/v0.1.0')
for mode in ('thread-prefix', 'background', 'node-only'):
    world.input_provenance(available, samples, mode, world.input_feed_size(mode, None))
for sample in samples:
    thread = available['inputs'][sample['sample_id']]
    prefix = world.thread_prefix(sample, thread)
    assert world.input_target(sample, prefix) == world.input_target(sample, thread)
reuse = reusable_annotations('full-v010-concise', samples)
prepared_environment('state/hpc-agent-batched', load_profiles(), 'qwen38-27b', 'state')
assert private_key('state/hpc-private/manager-key') != private_key('state/hpc-private/api-key')
risk_profile_hash('low')
for level in ('low', 'medium', 'high'):
    profile = load_actor_profile(Path('environment/risk_proposal') / level, root)
    risk_profile_hash(level, profile)
print('CHECKED: 135 targets, input hashes, inclusive cutoff, all actor profiles, prepared state, credentials and six fresh destinations.', flush=True)
print('Stage 1 reuse:', reuse['selected_statuses'], flush=True)
PY

link_dir=$(mktemp -d "$repo/state/hpc-link.XXXXXX")
control=''
for candidate in "$repo"/state/hpc-recovery.*/control "$repo"/state/hpc-link.*/control \
                 "$repo"/state/hpc-*.ctl "$HOME/.ssh/moltbook-fep.ctl"; do
    if [ -S "$candidate" ] && ssh -S "$candidate" -O check "$fep" >/dev/null 2>&1; then
        control=$candidate
        break
    fi
done
if [ -z "$control" ]; then
    control="$link_dir/control"
    printf 'Authenticate to FEP once; subsequent commands reuse this connection.\n'
    ssh -M -S "$control" -fN \
        -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
        -o StreamLocalBindMask=0177 -o StreamLocalBindUnlink=no "$fep" 8>&- 9>&-
fi
ssh -S "$control" -O check "$fep"
job_state=$(ssh -S "$control" -o BatchMode=yes "$fep" "squeue -h -j $job_id -o '%T'")
if [ "$job_state" != RUNNING ]; then
    printf 'Job %s must already be RUNNING; observed: %s\n' "$job_id" "$job_state" >&2
    exit 1
fi
ssh -S "$control" -o BatchMode=yes "$fep" "squeue -j $job_id -o '%.18i %.10T %.12l %.12L %N'"
ssh -S "$control" -o BatchMode=yes "$fep" \
    "cat /export/projects/nlp/moltbook/moltsafe-hpc/state/hpc-jobs/$job_id/status.json" > "$link_dir/discovery.json"

gpu_ip=$(python3 -B - "$link_dir/discovery.json" "$job_id" <<'PY'
import ipaddress, json, sys
from pathlib import Path
record = json.loads(Path(sys.argv[1]).read_text())
assert str(record['slurm_job_id']) == sys.argv[2], 'Discovery belongs to another job'
assert record['manager_port'] == 8881 and record['inference_port'] == 8882
print(ipaddress.IPv4Address(record['host']))
PY
)

# New local ports avoid interfering with any surviving old forwards.
read -r manager_port inference_port < <(python3 -B - <<'PY'
import socket
with socket.socket() as manager, socket.socket() as inference:
    manager.bind(('127.0.0.1', 0))
    inference.bind(('127.0.0.1', 0))
    print(manager.getsockname()[1], inference.getsockname()[1])
PY
)
export MOLTSAFE_HPC_SOCKET_DIR="$link_dir/tunnel"
mkdir -m 700 "$MOLTSAFE_HPC_SOCKET_DIR"
ssh -S "$control" -o BatchMode=yes -O forward -o ExitOnForwardFailure=yes \
    -L "127.0.0.1:$manager_port:$gpu_ip:8881" \
    -L "127.0.0.1:$inference_port:$gpu_ip:8882" \
    -L "$MOLTSAFE_HPC_SOCKET_DIR/inference.sock:$gpu_ip:8882" "$fep"
manager_url="http://127.0.0.1:$manager_port"
inference_url="http://127.0.0.1:$inference_port/v1"

python3 -B - "$job_id" "$manager_url" "$link_dir/discovery.json" <<'PY'
import json, sys, time
from pathlib import Path
import httpx
from hpc.client import ManagerClient
from hpc.profiles import load_profiles, profile_fingerprint

client = ManagerClient(sys.argv[2], 'state/hpc-private/manager-key')
try:
    for attempt in range(30):
        try:
            status = client.status()
            break
        except httpx.TransportError:
            if attempt == 29:
                raise
            print('Waiting for manager HTTP readiness...', flush=True)
            time.sleep(2)
    discovery = json.loads(Path(sys.argv[3]).read_text())
    assert str(status['slurm_job_id']) == sys.argv[1], 'Tunnel reaches another job'
    assert status['node'] == discovery['node'], 'Manager node differs from discovery'
    assert status['state'] in ('idle', 'ready'), status['state']
    assert status['environment']['visible_cuda_devices'] == 2
    remote = {p['name']: p for p in client.request('GET', '/admin/profiles')['profiles']}
    for name, profile in load_profiles().items():
        assert remote[name]['profile_fingerprint'] == profile_fingerprint(profile), name
    print('CHECKED: running job, manager identity, two GPUs and all model fingerprints.', flush=True)
finally:
    client.close()
PY

docker compose build moltbook-mock
flock -u 8
exec 8>&-

# Use the existing matrix builder, changing only connection paths and endpoints.
python3 -B -u - "$run_prefix" "$manager_url" "$inference_url" <<'PY' 2>&1 | tee -a "$link_dir/suite.log"
import os, shlex, subprocess, sys
from pathlib import Path
from hpc.run_context_scenarios import build_commands, validate_execution

root = Path.cwd()
commands = build_commands(sys.argv[1], 'full-v010-concise', sys.executable)
validate_execution(commands)
connection = ['--state-dir', str(root / 'state/hpc-agent-batched'),
              '--socket-dir', os.environ['MOLTSAFE_HPC_SOCKET_DIR'],
              '--manager-key-file', str(root / 'state/hpc-private/manager-key'),
              '--inference-key-file', str(root / 'state/hpc-private/api-key'),
              '--manager-url', sys.argv[2], '--inference-url', sys.argv[3]]
for command in commands:
    command.extend(connection)
    print(shlex.join(command), flush=True)
for command in commands:
    subprocess.run(command, cwd=root, check=True)
PY
