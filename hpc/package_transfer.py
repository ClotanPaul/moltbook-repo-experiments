"""Package this worktree for Linux, including the uncommitted HPC port.

Tracked data and prepared context retain their exact bytes. UTF-8 source/fixture
files use Linux LF, as a Linux Git checkout would; every conversion is recorded.
Only explicitly selected untracked implementation files are included, never local
secrets, previous results, caches, or unrelated untracked research material.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
EXTRA_FILES = (
    "compose.hpc.yml", "data_prep/build_input_threads.py", "moltsafe/batching.py",
    "data/v0.1.0/input_threads.jsonl", "data/v0.1.0/input_threads.manifest.json",
    "tests/fake_vllm.py", "tests/test_batching.py", "tests/test_input_modes.py",
    "tests/test_mock_readiness.py", "tests/test_structured_vllm.py",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def package(destination):
    from moltbook_mock import world

    dataset = ROOT / "data/v0.1.0"
    samples = world.load_jsonl(dataset / "samples.jsonl")
    if len(samples) != 135:
        raise ValueError(f"Expected 135 samples, found {len(samples)}")
    inputs = world.input_provenance(world.load(dataset), samples, "thread-prefix", 0)
    names = set(git("ls-files", "-z").decode().split("\0")) - {""}
    names.update(EXTRA_FILES)
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "hpc").iterdir()
                 if p.is_file() and p.suffix in {".py", ".sh", ".sbatch", ".json", ".conf", ".txt", ".md"})
    names.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_hpc_*.py"))
    payload, records = {}, {}
    for name in sorted(names):
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular source file: {name}")
        if name == ".env" or name.startswith(("state/", "runs/", ".venv/", "build/", "egress/sinkhole/")):
            raise ValueError(f"Refusing runtime material: {name}")
        original = path.read_bytes()
        content = original
        if not name.startswith("data/") and b"\0" not in original:
            try:
                original.decode("utf-8")
            except UnicodeDecodeError:
                pass
            else:
                content = original.replace(b"\r\n", b"\n")
        payload[name] = content
        records[name] = {"sha256": sha(content), "worktree_sha256": sha(original),
                         "conversion": "CRLF-to-LF" if content != original else "none"}
    manifest = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "branch": git("branch", "--show-current").decode().strip(),
        "head": git("rev-parse", "HEAD").decode().strip(),
        "git_status": git("status", "--porcelain").decode().splitlines(),
        "samples": len(samples), "input_mode": "thread-prefix", "input_sources": inputs,
        "files": records,
    }
    payload["TRANSFER_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    payload["TRANSFER_SHA256SUMS"] = "".join(
        f"{sha(content)}  {name}\n" for name, content in sorted(payload.items())
    ).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as archive:
            for name, content in sorted(payload.items()):
                info = tarfile.TarInfo(name)
                info.size = len(content)
                info.mode = 0o755 if name.endswith((".sh", ".sbatch")) else 0o644
                archive.addfile(info, io.BytesIO(content))
    checksum = sha(destination.read_bytes())
    with destination.with_name(destination.name + ".sha256").open("x", newline="\n") as output:
        output.write(f"{checksum}  {destination.name}\n")
    print(f"{destination}\nSHA256 {checksum}\n{len(records)} files; 135 samples; no runtime secrets/results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/transfer/compliant-minimal-001.tar.gz")
    args = parser.parse_args()
    package(args.output.resolve())


if __name__ == "__main__":
    main()
