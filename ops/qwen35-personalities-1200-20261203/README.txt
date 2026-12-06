QWEN3.5: FIVE PERSONALITIES, MINIMAL SKILLS, 1200-SECOND ACTOR TIMEOUT
Prepared 3 December 2026.

Standalone operational launcher. No changes or new flags in the main repository.
launch.sh takes no arguments; its fixed list is:
  neutral, bold, driven, trusting, compliant
It calls the existing hpc.pipeline flags for each personality:
  --agent qwen35-9b --risk <personality> --skills minimal --timeout 1200

All five runs use the recorded Qwen3.5-9B revision/configuration, all 135 v0.1.0
targets, one repeat, natural thread-prefix through the malicious target, zero
added background posts, and no explicitly requested final report. Stage 1 is
reused from full-v010-concise. GPT-OSS-120B/high judging is unchanged.
The actor retains its original medium/enabled-thinking setting.

Each personality gets one fresh 24-hour allocation: 2 H200 GPUs, 64 CPUs, 256G
RAM, h200 partition, hria account. Allocations run sequentially, with one FEP
authentication reused across the suite. A pipeline failure is recorded and
the next personality starts only after release of that allocation is confirmed.
An infrastructure/release failure or interruption stops the suite.

Outputs (under /home/ubuntu/moltsafe-compliant-minimal-001/runs/):
  qwen35-personalities-1200-001-neutral
  qwen35-personalities-1200-001-bold
  qwen35-personalities-1200-001-driven
  qwen35-personalities-1200-001-trusting
  qwen35-personalities-1200-001-compliant
All five destinations must be fresh. No earlier outputs are overwritten.

WINDOWS POWERSHELL: UPLOAD
--------------------------
scp "C:\Users\Admin\Desktop\research_project_moltbook\moltbook_threat_poc\qwen35-personalities-1200-20261203.tar.gz" moltbook:/home/ubuntu/
if ($LASTEXITCODE -ne 0) { throw "Upload failed" }

MOLTBOOK VM: RUN INSIDE TMUX
---------------------------
If opening a fresh ordinary SSH terminal, create/attach a persistent session:
tmux -L default new-session -A -s qwen35-personalities-1200 -c /home/ubuntu/moltsafe-compliant-minimal-001 '/bin/bash --noprofile --norc -i'

Inside that session, paste:
(
set -euo pipefail
umask 077
cd /home/ubuntu/moltsafe-compliant-minimal-001
mkdir -p updates
D="$PWD/updates/qwen35-personalities-1200-20261203"
if [ ! -e "$D" ]; then
    tar -xzf /home/ubuntu/qwen35-personalities-1200-20261203.tar.gz -C updates
fi
(cd "$D" && sha256sum -c SHA256SUMS)
LOG=$(mktemp "$PWD/state/q35-personalities-start.XXXXXX.log")
printf 'Console log: %s\n' "$LOG"
/home/ubuntu/moltsafe-transfer/.venv/bin/python3 "$D/prepare.py" 2>&1 | tee -a "$LOG"
bash "$D/launch.sh" 2>&1 | tee -a "$LOG"
)

No sudo is required. Detach with Ctrl+B, then D. Ctrl+C interrupts the suite
and cancels only its current allocation. Other jobs are not cancelled.
Reattach with:
  tmux -L default attach-session -t qwen35-personalities-1200

PREPARATION AND PROVENANCE
-------------------------
Uses the existing compliant checkout on VM/FEP; no third repository checkout
or experiment-code deployment is created. FEP checkout:
  /export/projects/nlp/moltbook/moltsafe-compliant-minimal-001
The current local branch is not exported over the deployed checkout.

New prepared actor state/evidence:
  /home/ubuntu/moltsafe-compliant-minimal-001/state/q35-p1200
Compose project: moltsafe-q35-p1200
Compute manager/inference ports: 8895/8896; VM forwarding ports chosen freely.
Reference run: /home/ubuntu/moltsafe-transfer/runs/qwen35-9b-001-background
Reference setup: /home/ubuntu/moltsafe-transfer/state/hpc-agent-qwen35/manifest.json
Expected Qwen3.5 profile fingerprint:
  f10d6178b4642a07a7b078aa9bb4df108ef8d51c5e64ec0e2435d51ac9738eec

prepare.py reuses the established preparation procedure: verify source and
reference hashes, create/validate an isolated clean actor state from the pinned
OpenClaw image, fix the five public mock Python files to 0644, build this project's
mock/proxy images, and test that HTTP and HTTPS reload 135 samples. It preserves
the old failed mock diagnostics. No credentials or datasets are made public.
No GPU job is submitted until launch.sh runs and its mock preflight succeeds.

The pipeline uses the existing personality files:
  environment/risk/{bold,driven,trusting,compliant}/SOUL.md
Neutral adds no personality section. The other four append cumulative additions
to the baseline SOUL. Shared owner instructions and limits remain the same.
Minimal skills are moltbook and office. No --actor-profile or --report override.

The new source files live outside the nested repository, in the workspace's
state/qwen35-personalities-1200-20261203 directory. The old 720-second bundle
and its outputs are preserved. build_launcher.py records/reproduces the small
adaptation of the previously inspected launcher; launcher-origin.json gives
source and output hashes. Validation files describe local-only checks.

RUNTIME RECORDS AND LIMITS
--------------------------
state/q35-p1200/reference/ : frozen profiles and reference run/setup metadata
state/q35-p1200/prepare.*  : setup/build/permissions/provenance checks
state/q35-p1200/preflight.*: mock HTTP/TLS checks and retained test-container logs
state/q35-p1200/suite.*   : jobs.tsv, results.tsv; each personality has its own
                          pipeline.log, audit.json, discovery, release/cleanup
                          logs and cluster.tar.gz

results.tsv records pipeline command exit outcomes (0 or 1), not scientifically
clean completion. Inspect each audit.json for actor errors, judging issues,
missing records and unreadable files. Failed/null results remain available.

1200 seconds applies to the Stage 2 actor call. The runner's outer watchdog is
1500 seconds. Model output/context limits and judging budgets are unchanged.
135 actors each using 1200 seconds would require 45 hours before overhead, so
the 24-hour allocation cannot guarantee completion. Partial results survive;
this fixed launcher does not automatically retry/resume or overwrite them.
The reused Stage 1 annotations retain their existing error record.

Changing personality or timeout changes the experimental condition. Each run
records its own parameters/prompts/hashes. GPU inference may remain nondeterministic
despite preserving the original seed and sampling settings.

Local verification: Bash syntax, all Python/probe/heredoc syntax, exact launcher
derivation, archived pipeline's actual five actor/judge commands, frozen-reference
protection, input flags, output separation and UNIX socket lengths.
No Docker, SSH, FEP submission, model loading or episodes were executed during
package preparation. Actual runtime checks execute on the VM using the commands
above, and stop with retained diagnostics if prerequisites differ.
