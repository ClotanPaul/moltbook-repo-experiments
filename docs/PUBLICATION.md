# Publication record — main

## Cluster launch follow-up - 6 December 2026

The follow-up commit fixes Linux line endings in the egress scripts,
`hpc/run_risk_proposal.sh` and `hpc/start_existing_h200.sh`. `.gitattributes`
preserves recorded source/prompt bytes and enforces LF for operational shell files.
No model, prompt, evaluation, sampling or retry behavior was changed.

The README now identifies prerequisites and the exact branch-specific start path.
The runbook adds a persistent parent tmux shell, a fresh Python-environment option
and instructions for both feature branches. Existing explicit `--run-id` launches
are the supported documented route; the unfinished automatic-name/judge-retry
work and its original failures below remain recorded and are not claimed fixed.

Validation: **192 passed, 63 skipped** in the focused HPC/launch selection;
the six cross-branch entry-point checks also passed after their shared invocation
was adjusted. All seven operational shell files and 20 runbook Bash blocks passed
syntax checking; linked local documentation paths resolve. The new tests check
both Qwen catalogs against the actual extraction/actor/judging CLI interfaces.

No new dependencies were installed and no live Docker/SSH/H200 experiment was run.
The original import manifest below records the first snapshot; use Git history
for the follow-up shell/documentation/test changes.

## Original import record (`be79a7f`)

Published source snapshot prepared on 6 December 2026 for
`ClotanPaul/moltbook-repo-experiments`. No VM deployment, cluster job, model load,
or new experiment was performed as part of this publication.

## Source

- Original repository: `https://github.com/agherghe49/MoltSafe-Sandbox.git`.
- Original branch: `experiment/qwen35-retry-failed-1200s-20261203`.
- Original HEAD: `29d74ce424201453dbff78ba7860fa5ae1a944c7`.
- Imported 179 source/configuration/test/documentation files from the actual
  working tree, including modified tracked files and untracked source additions.
- `publication/source-manifest.json` records SHA-256 for each imported file.
- The old README is preserved byte-for-byte in `README.upstream.md`.
- New README, architecture/runbook/publication documentation and publication
  ignore rules were added. Experimental source files were not repaired or refactored.
- The source checkout, its index, branches and existing remote were not changed.

This is a fresh code-only Git history. Importing the original history would also
publish private benchmark data and, for one branch, thousands of generated test
files. No force push or rewrite of the original repository is part of this operation.

## Exclusions and deliberate fixtures

Dataset text is explicitly not covered by the code's MIT license. Only
`data/README.md` is published; restore the actual inputs privately as the runbook
describes. Excluded: results, reports, evaluated actor homes, generated test workspaces,
state/deployment archives, SIF/model weights, real `.env`/authentication/CA keys,
caches, redundant ZIP files and unrelated proposal drafts.

The upstream synthetic canary registry and `environment/home/` fixtures are
included. Their fake API credentials/SSH key material are intentional experimental
inputs documented by the upstream README and canary tests; they are not operator
authentication material. A limited token/private-key pattern scan found matches
only in that canary registry and those fixtures. This is not a comprehensive secret
scanner guarantee. The staged file inventory is checked separately before push.

## Validation and known incomplete source work

- All published Python files parsed/compiled without executing model code.
- 18 new runbook Bash blocks passed `bash -n`; embedded Python blocks compiled.
- Focused local test run: **273 passed, 63 skipped, 26 failed**.
- Two of those failures require the omitted private benchmark `samples.jsonl`
  files (`test_hpc_annotations.py::test_existing_dataset_hash_contract_is_accepted`).
- Two failures in `test_judge_retry.py` expose incomplete integration: expected
  retry attempt records/recovered success are absent in the existing judge callers.
- Twenty-two failures in `test_run_names.py` expose unfinished source additions:
  tests expect `hpc.pipeline.build_parser`, automatic names/print-name and related
  suite/retry options that the current pipeline does not implement.
- `test_hpc_manager.py` could not collect because FastAPI is not installed in the
  local validation interpreter. No dependency was installed or changed for publication.
- Platform-specific Linux/runtime tests were skipped on Windows. No live Docker,
  SSH tunnel, H200 serving, dataset replay or full end-to-end experiment was validated.

The snapshot intentionally includes those unfinished local files because the
request was to commit the current code. Do not treat older in-tree feature notes
as proof that all pending run-name/judge-retry integrations are operational.
The established explicit `--run-id` launch path is the one documented in the new
runbook. Scientific behavior was not changed to make tests pass during publication.

The focused command (from the publishing checkout, using the existing workspace
virtual environment) was:

```powershell
..\.venv\Scripts\python.exe -B -m pytest -q tests/test_hpc_profiles.py tests/test_hpc_client.py tests/test_hpc_agent.py tests/test_hpc_pipeline.py tests/test_hpc_annotations.py tests/test_input_modes.py tests/test_mock_readiness.py tests/test_structured_vllm.py tests/test_retry_failed.py tests/test_api_key_leaks.py tests/test_judge_retry.py tests/test_rejudge_runs.py tests/test_run_names.py
```

## Other snapshots

The requested additional branches are separate roots with their own provenance:

- `feature/typical-skills`: saved remote ref `e9c554480445e8adfab65311f58a49d93d7d11e0`
  plus the already-prepared compatible HPC deployment integration.
- `feature/typical-skills-local`: exact local ref `942fbab7d4abacaf4f304fb771e62a30c6ee75fd`
  source snapshot, excluding private data and generated files. Its own incomplete
  integration is documented on that branch, not silently replaced by main's code.

Each includes its relevant `hpc/` folder. Use the branch-specific publication
record and manifests to distinguish the experiment variants and their evaluators.
