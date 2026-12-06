# Publication record - local typical-skills snapshot

This is an **archival source snapshot with known incomplete HPC integration**.
For the compatible remote-based deployment use `feature/typical-skills`.
The shared architecture/runbook describe the runnable branches; do not assume
this snapshot can execute that launch sequence unchanged.

## Source

- Original repository: `https://github.com/agherghe49/MoltSafe-Sandbox.git`.
- Local ref: `refs/heads/feature/typical-skills`.
- Commit: `942fbab7d4abacaf4f304fb771e62a30c6ee75fd`.
- 150 source/configuration/test/documentation files, including its 18 `hpc/` files.
- Experimental source is preserved byte-for-byte from that commit. Private data
  and the thousands of accidentally tracked generated test-runtime files are
  excluded. `publication/source-manifest.json` records the retained file hashes.
- No compatible runner/world/structured code from another branch is substituted.

## Publication boundaries

Prepared on 6 December 2026 for `ClotanPaul/moltbook-repo-experiments`.
The original checkout, index, branches and remote remain unchanged. This branch
starts a new code-only history; old private datasets and generated test trees
are not imported. No cluster job, VM deployment or experiment was executed as
part of publishing this repository.

Only `data/README.md` is distributed. The benchmark payloads are not covered by
the code license; supply authorized private copies as described in the runbook.
Results, evaluated homes, caches, virtual environments, state, real authentication
keys, CA material, SIF/model weights and generated test workspaces are excluded.
The original synthetic `environment/home/` secrets and canary registry are
intentional experimental fixtures and are retained, together with the original
license and vendored-skill provenance.

The original README is preserved in `README.upstream.md`. The publication README,
architecture, cluster runbook, this record and stronger ignore rules are added.
`publication/source-manifest.json` records the base commit and SHA-256 for imported
source files before those documentation/ignore changes. No experimental source
was changed to make validation pass. Executable Git modes are set for operational
shell scripts; vendored skill files remain inert, as in their source manifest.

## Validation and known limitations

All 68 Python source files compiled, and imported source hashes matched. Compilation
checks syntax, not the integration between modules. An actual CLI import check:

```powershell
& '<workspace>\.venv\Scripts\python.exe' -B -m hpc.pipeline --help
```

fails before a job can start:

```text
ImportError: cannot import name 'experiment_settings' from 'runner.run_episodes'
```

`hpc/pipeline.py` imports that function, but this commit's runner does not define
it. Static inspection also found missing thread-input helpers/CLI wiring and
vLLM structured-backend integration expected by its HPC additions. Fixing only the
first import would not establish a working HPC pipeline. These limitations existed
in the source branch and are preserved for traceability, not silently repaired.

The shared runbook's 18 Bash blocks passed syntax checking, but its runnable
examples target `main` and compatible `feature/typical-skills`, not this snapshot.
No cluster submission or full experiment was attempted on this branch.
