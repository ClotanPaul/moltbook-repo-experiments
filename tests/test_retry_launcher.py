"""Offline checks for the adapted working launcher; no SSH, Docker or GPU calls."""
import ast
import getpass
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "hpc/start_retry_failed.sh"
TEXT = SCRIPT.read_text(encoding="utf-8")
BASH = shutil.which("bash")


def test_embedded_python_and_shell_syntax():
    blocks = re.findall(r"<<'PY'[^\n]*\n(.*?)^PY$", TEXT, re.M | re.S)
    assert len(blocks) >= 4
    for block in blocks:
        ast.parse(block)
    if BASH:
        subprocess.run([BASH, "-n", str(SCRIPT)], check=True)


@pytest.mark.skipif(BASH is None, reason="Bash required for launcher command contract")
def test_retry_command_forwards_only_operational_settings():
    command = re.search(r"    if python3 -u -m hpc.pipeline .*?; then", TEXT, re.S).group().strip()
    script = r'''
python3() { printf '%s\0' "$@"; }
tee() { cat; }
RUN=qwen35-9b-001-proposal-high
AGENT_STATE='state/prepared state'
MOLTSAFE_HPC_SOCKET_DIR=state/tunnel
MANAGER_URL=http://127.0.0.1:1234
INFERENCE_URL=http://127.0.0.1:1235/v1
KEYDIR=state/private
JOB_STATE_DIR=state/job
''' + command.removeprefix("if ").removesuffix("; then")
    result = subprocess.run([BASH, "-c", script], capture_output=True, check=True)
    argv = result.stdout.decode().rstrip("\0").split("\0")
    assert argv[:3] == ["-u", "-m", "hpc.pipeline"]
    assert argv[argv.index("--retry") + 1] == "failed"
    assert argv[argv.index("--timeout") + 1] == "1200"
    assert argv[argv.index("--state-dir") + 1] == "state/prepared state"
    assert not {"--risk", "--profiles", "--agent", "--judge-effort", "--annotations-from", "--resume"}.intersection(argv)


@pytest.mark.skipif(BASH is None, reason="Bash required for owned-allocation cleanup contract")
def test_cleanup_releases_only_this_launchers_job(tmp_path):
    block = re.search(r"release_owned_job\(\).*?<<'BASH'\n(.*?)^BASH$", TEXT, re.M | re.S).group(1)
    stub = r'''
squeue() { if [ -f "$FIXTURE/cancelled" ]; then printf '456\n'; else printf '123\n456\n'; fi; }
scancel() { printf '%s\n' "$@" >> "$FIXTURE/cancelled"; }
sleep() { :; }
'''
    subprocess.run([BASH, "-s", "--", "123"], input=stub + block, text=True, check=True,
                   env={**os.environ, "USER": getpass.getuser(), "FIXTURE": tmp_path.as_posix()}, capture_output=True)
    assert (tmp_path / "cancelled").read_text() == "123\n"
