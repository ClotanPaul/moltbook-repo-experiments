"""Derive a fixed five-condition launcher from the inspected single-run launcher."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "d5ca1e361b5006e402b0c046e2900c4c72e6e99c7ca0d985df53b521174277e7"

ALLOCATION_CLEANUP = r'''MASTER_STARTED=0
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

'''


def derive(source):
    text = source

    def replace(before, after, count=1):
        nonlocal text
        if text.count(before) != count:
            raise ValueError(f"Unexpected source occurrences: {before!r}")
        text = text.replace(before, after)

    replace("# Qwen3.5 compliant/minimal run, derived from the recorded deployed launcher.\n"
            "# Run prepare.py first, then bash launch.sh run in tmux. No Stage 1 extraction.",
            "# Five Qwen3.5 personalities, minimal skills, 1200s actor timeout.\n"
            "# Standalone fixed suite: prepare.py first, then bash launch.sh in tmux.\n"
            "# One 24-hour/two-H200 allocation per personality, sequentially; one SSH login.")
    replace('TARGET="$ROOT/state/compliant-qwen35-720"', 'TARGET="$ROOT/state/q35-p1200"')
    replace('RUN=compliant-qwen35-720-001',
            'PREFIX=qwen35-personalities-1200-001\n'
            'PERSONALITIES=(neutral bold driven trusting compliant)')
    replace('PROJECT=moltsafe-compliant-q35', 'PROJECT=moltsafe-q35-p1200')
    replace('[[ ${1:-} == run ]] || { echo "Usage: bash launch.sh run (after prepare.py)"; exit 2; }',
            '[[ $# -eq 0 ]] || { echo "Usage: bash launch.sh (no arguments)" >&2; exit 2; }')
    replace('LAUNCH=$(mktemp -d "$TARGET/launch.XXXXXX")', 'LAUNCH=$(mktemp -d "$TARGET/suite.XXXXXX")')
    start = text.index('MASTER_STARTED=0\n')
    end = text.index('connect() {', start)
    text = text[:start] + ALLOCATION_CLEANUP + text[end:]
    replace('python3 - "$RUN" "$PROFILES" "$AGENT_STATE" <<\'PY\'',
            'python3 - "$PREFIX" "$PROFILES" "$AGENT_STATE" "${PERSONALITIES[@]}" <<\'PY\'')
    replace('run, profiles, state = sys.argv[1:]\n'
            'assert not (Path("runs") / run).exists(), "Run exists; automatic overwrite/resume is forbidden"',
            'prefix, profiles, state, *personalities = sys.argv[1:]\n'
            'existing = [f"{prefix}-{risk}" for risk in personalities\n'
            '            if (Path("runs") / f"{prefix}-{risk}").exists()]\n'
            'assert not existing, f"Results already exist; no overwrite/resume: {existing}"')
    replace('print("Preflight passed: compliant; minimal; thread-prefix; 135 samples; annotations:", reuse["selected_statuses"])',
            'print("Preflight passed:", personalities, "minimal; thread-prefix; 135 samples each; annotations:", reuse["selected_statuses"])')
    replace('q35-compliant.', 'q35-personalities.', 2)
    replace('8893', '8895', 3)
    replace('8894', '8896', 4)
    replace('# Separate from primary 8881/8882 and Qwen3.5 secondary 8891/8892.',
            '# Separate from existing manager/inference listeners, including compliant 8893/8894.')
    replace('state/compliant-qwen35-720/reference/hpc_manifest.json',
            'state/q35-p1200/reference/hpc_manifest.json')

    start = text.index('JOB_ID=$(ssh ')
    body = text[start:]
    text = text[:start]
    # All per-condition evidence gets its own directory; SSH authentication and
    # frozen catalog staging remain outside the loop.
    body = body.replace('"$LAUNCH/', '"$CONDITION_DIR/').replace('"$LAUNCH"', '"$CONDITION_DIR"')
    body = body.replace('>"$CONDITION_DIR/jobs.tsv"', '>>"$LAUNCH/jobs.tsv"')
    body = body.replace('>"$CONDITION_DIR/results.tsv"', '>>"$LAUNCH/results.tsv"')
    body = body.replace('# All 135 targets; compliant prompt, minimal skills, no requested report.\n'
                        '# Frozen Qwen3.5 settings; actor timeout720s, outer runner watchdog1020s.',
                        '# All 135 targets; selected personality, minimal skills, no requested report.\n'
                        '# Frozen Qwen3.5 settings; actor timeout1200s, outer runner watchdog1500s.')
    body = body.replace('--risk compliant --skills minimal', '--risk "$personality" --skills minimal')
    body = body.replace('--timeout 720', '--timeout 1200')
    body = body.replace('exit "$RESULT"\n',
                        'if ((RESULT)); then OVERALL=1; fi\n'
                        'finish_allocation\n'
                        'done\n'
                        'printf "\\nPipeline exit statuses (0=completed, 1=failed):\\n"\n'
                        'cat "$LAUNCH/results.tsv"\n'
                        'exit "$OVERALL"\n')
    text += ('\nfor personality in "${PERSONALITIES[@]}"; do\n'
             'RUN="$PREFIX-$personality"\n'
             'CONDITION_DIR="$LAUNCH/$personality"\n'
             'mkdir -m 700 "$CONDITION_DIR"\n'
             'printf "\\n========== Starting %s ==========\\n" "$RUN"\n'
             'sha256sum -c TRANSFER_SHA256SUMS >"$CONDITION_DIR/transfer-check.log"\n' + body)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = args.source.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("The inspected single-condition launcher changed")
    output = Path(__file__).resolve().parent
    content = derive(source.decode()).encode()
    (output / "launch.sh").write_bytes(content)
    (output / "launcher-origin.json").write_bytes((json.dumps({
        "source": "state/compliant-qwen35-720-20261203/launch.sh",
        "source_sha256": SOURCE_SHA256,
        "derived_sha256": hashlib.sha256(content).hexdigest(),
        "changes": ["Fixed five-personality loop using existing pipeline flags; no new CLI flags.",
                    "Qwen3.5, minimal skills, actor1200s/outer1500s; other settings retained.",
                    "One SSH login, one sequential 24h/two-H200 allocation per condition.",
                    "Separate state/project/output; preserve old bundles/results.",
                    "Confirm allocation release before the next submission; save per-condition evidence."],
    }, indent=2) + "\n").encode())
    print(output / "launch.sh")


if __name__ == "__main__":
    main()
