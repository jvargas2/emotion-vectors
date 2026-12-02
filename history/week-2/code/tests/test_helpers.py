"""paths, files, cli and gpu: the small shared helpers."""

import io
import subprocess
import sys

import pytest

from emotion_vectors import cli, gpu, paths
from emotion_vectors.files import read_jsonl, write_jsonl


def test_paths_are_inside_the_repo():
    assert (paths.ROOT / "pyproject.toml").exists()
    assert paths.DATA == paths.ROOT / "data" and paths.OUTPUTS == paths.ROOT / "outputs"
    assert paths.VECTORS == paths.ROOT / "outputs" / "extract" / "vectors.npz"


def test_jsonl_round_trip_skips_blank_lines(tmp_path):
    rows = [{"a": 1, "text": "x\ny"}, {"b": [1, 2]}]
    p = tmp_path / "r.jsonl"
    write_jsonl(p, rows)
    assert p.read_text().count("\n") == 2
    p.write_text(p.read_text() + "\n  \n")
    assert read_jsonl(p) == rows


def test_line_buffered_stdout(monkeypatch):
    stream = io.TextIOWrapper(io.BytesIO())
    monkeypatch.setattr(sys, "stdout", stream)
    cli.line_buffered_stdout()
    assert stream.line_buffering
    monkeypatch.setattr(sys, "stdout", io.StringIO())  # no reconfigure(): left alone
    cli.line_buffered_stdout()


def test_gpu_free_gib_parses_nvidia_smi(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="12288, 3072\n")

    monkeypatch.setattr(gpu.subprocess, "run", fake_run)
    assert gpu.gpu_free_gib() == pytest.approx(9.0)
    assert seen["cmd"][0] == gpu.NVIDIA_SMI


def test_smoke_still_exports_the_gpu_check():
    from emotion_vectors import smoke

    assert smoke.gpu_free_gib is gpu.gpu_free_gib and smoke.NEED_GIB == gpu.NEED_GIB
