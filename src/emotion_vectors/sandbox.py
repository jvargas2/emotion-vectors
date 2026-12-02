"""Run model-written code against unit tests, safely.

Test C grades a reply by running it: pull the code out of the reply, append the task's
tests, and execute it in a bubblewrap sandbox (read-only filesystem, no network, private
/tmp, time limit). Needs `bwrap` on the PATH.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path


def extract_code(text: str) -> str:
    """The last fenced code block; if the reply was cut off inside a block, what's after the
    last opening fence. Never the prose itself (running prose as code is a false failure)."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1]
    opened = re.split(r"```(?:python|py)?\s*\n", text)
    return opened[-1] if len(opened) > 1 else ""


def run_tests(code: str, test: str, entry_point: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Run the candidate against the tests in a sandbox. Returns (passed, error text)."""
    program = f"{code}\n\n{test}\n\ncheck({entry_point})\nprint('ALL TESTS PASSED')\n"
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "run.py").write_text(program)
        cmd = ["bwrap", "--ro-bind", "/", "/", "--tmpfs", "/tmp", "--bind", tmp, "/tmp/work",
               "--dev", "/dev", "--proc", "/proc", "--unshare-all", "--die-with-parent",
               "--chdir", "/tmp/work", "timeout", str(int(timeout)), "python3", "-I", "run.py"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 5, check=False)
        except subprocess.TimeoutExpired:
            return False, "Timed out"
    if p.returncode == 0 and "ALL TESTS PASSED" in p.stdout:
        return True, ""
    if p.returncode == 124:
        return False, f"Timed out after {int(timeout)} seconds"
    err = (p.stderr or p.stdout).strip()
    return False, err[-1500:]
