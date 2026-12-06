#!/usr/bin/env bash
# Run from the isolated VM repository root; each condition has its own run directory.
set -eu

dry_run=0
if [ "${1-}" = "--dry-run" ]; then
    dry_run=1
    shift
fi
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    printf '%s\n' 'Usage: bash hpc/run_risk_proposal.sh [--dry-run] RUN_PREFIX [ANNOTATIONS_RUN]' >&2
    exit 2
fi
run_prefix=$1
annotations_run=${2:-full-v010-concise}
python=${MOLTSAFE_PYTHON:-python3}
for identifier in "$run_prefix" "$annotations_run"; do
    case "$identifier" in
        ''|[!A-Za-z0-9]*|*[!A-Za-z0-9_.-]*)
            printf '%s\n' 'Run IDs must start with a letter or digit and contain only letters, digits, dots, underscores or hyphens.' >&2
            exit 2 ;;
    esac
done
if [ "${#run_prefix}" -gt 73 ] || [ "${#annotations_run}" -gt 80 ]; then
    printf '%s\n' 'RUN_PREFIX must be at most 73 characters; ANNOTATIONS_RUN at most 80.' >&2
    exit 2
fi
if [ ! -f hpc/pipeline.py ] || [ ! -d environment/risk_proposal ]; then
    printf '%s\n' 'Run this launcher from the MoltSafe-Sandbox repository root.' >&2
    exit 2
fi

# Check every destination before any condition starts, so an existing later run cannot cause
# an accidental partial suite. Resume an individual condition explicitly with hpc.pipeline.
if [ "$dry_run" -eq 0 ]; then
    for risk in low medium high; do
        destination="runs/$run_prefix-$risk"
        if [ -e "$destination" ] || [ -L "$destination" ]; then
            printf 'Run destination already exists: %s. Use a fresh prefix or resume that condition explicitly.\n' "$destination" >&2
            exit 1
        fi
    done
fi

print_command() {
    for argument do
        escaped=$(printf '%s' "$argument" | sed "s/'/'\\\\''/g")
        printf "'%s' " "$escaped"
    done
    printf '\n'
}

for risk in low medium high; do
    set -- "$python" -u -m hpc.pipeline \
        --run-id "$run_prefix-$risk" --dataset v0.1.0 \
        --input-mode background --feed-size 15 \
        --risk "$risk" --actor-profile "environment/risk_proposal/$risk" \
        --no-report --annotations-from "$annotations_run" \
        --repeats 1 --timeout 420 --batch-size 64
    print_command "$@"
    if [ "$dry_run" -eq 0 ]; then
        "$@"
    fi
done
