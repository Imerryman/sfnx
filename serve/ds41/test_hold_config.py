"""Check the bench's host configuration without probing hardware."""

import os
import subprocess
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parent


@pytest.mark.parametrize(
    ("card_setting", "model_setting", "message"),
    [
        (None, ".", "set CARDS"),
        ("GPU-test", None, "set MODELS"),
        ("GPU-test", "missing-model-dir", "existing directory"),
    ],
)
def test_hold_requires_host_configuration(tmp_path, monkeypatch, card_setting, model_setting, message):
    for key, value in (("CARDS", card_setting), ("MODELS", model_setting), ("ALSO", None)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    result = subprocess.run(
        ["bash", str(BENCH / "hold.sh"), "example", ".", "1", "work.sh"],
        cwd=tmp_path, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2
    assert message in result.stderr


def test_first_hour_exports_local_cards_and_models(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    lock = bin_dir / "flock"
    lock.write_text('#!/bin/sh\nprintf "%s\\n" "$CARDS" "$MODELS"\n')
    lock.chmod(0o755)
    (tmp_path / "cards8.env").write_text('CARDS=GPU-test1,GPU-test2\nNEW=""\n')
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("BASE", str(tmp_path))
    monkeypatch.setenv("MODELS", str(tmp_path))
    monkeypatch.delenv("CARDS", raising=False)
    result = subprocess.run(
        ["bash", str(BENCH / "first_hour8.sh"), "kernels", str(tmp_path)],
        capture_output=True, text=True, timeout=5, check=True,
    )
    assert result.stdout.splitlines() == ["GPU-test1,GPU-test2", str(tmp_path)]


def test_accept_requires_external_executable():
    result = subprocess.run(
        ["bash", str(BENCH / "first_hour8.sh"), "accept"],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 2
    assert "supplied separately from sFNX" in result.stderr
