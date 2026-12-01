"""Regression tests through the release-facing command line entry points."""

import hashlib
import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import zipfile
from unittest.mock import Mock

import pytest

from agent.callbacks import find_latest_checkpoint, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_smoke_test import mock_bridge, smoke, train_command


def create_archive(path):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data", "{}")
        archive.writestr("policy.pth", "fixture")


def test_atomic_save_preserves_previous_checkpoint(tmp_path):
    final = tmp_path / "final_model.zip"
    create_archive(final)
    original = final.read_bytes()

    def interrupted_write(path):
        Path(path).write_bytes(b"partial")
        raise OSError("test interruption")

    with pytest.raises(OSError, match="test interruption"):
        save_checkpoint(Mock(save=interrupted_write), final)
    assert final.read_bytes() == original
    assert list(tmp_path.iterdir()) == [final]


def test_auto_resume_ignores_corrupt_checkpoints_but_does_not_restart_silently(tmp_path):
    good = tmp_path / "harvy_64_steps.zip"
    create_archive(good)
    (tmp_path / "harvy_128_steps.zip").write_bytes(b"corrupt")
    (tmp_path / "final_model.zip").write_bytes(b"corrupt")
    assert find_latest_checkpoint(str(tmp_path)) == str(good)
    good.unlink()
    with pytest.raises(ValueError, match="No intact checkpoint"):
        find_latest_checkpoint(str(tmp_path))


def test_train_resume_and_collection_using_two_local_bridges(tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    # Keep the training listener open while allocating an independent eval port.
    with mock_bridge() as train_port, mock_bridge() as eval_port:
        checkpoint = smoke(tmp_path, train_port)
        report = tmp_path / "collection.json"
        config = tmp_path / "smoke.yaml"
        cmd = [
            sys.executable, str(ROOT / "scripts/skill_live_test.py"), "--model", str(checkpoint),
            "--config", str(config), "--eval-port", str(eval_port), "--max-steps", "12",
            "--output", str(report),
        ]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        data = json.loads(report.read_text())
        first = data["evaluation"]["gather_8_logs"]["episodes"][0]
        assert first["success"] and first["steps"] == 8
        assert first["step_evidence"][-1]["inventory_counts"]["oak_log"] == 8
        assert first["action_overrides"] == 0
        assert data["checkpoint"]["reload_ok"]
        assert data["checkpoint"]["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    before = checkpoint.read_bytes()
    # Occupy a port without listening, so the launch fails without probing any
    # external host or racing a long-running service on a fixed port.
    with socketserver.TCPServer(("127.0.0.1", 0), socketserver.BaseRequestHandler,
                                bind_and_activate=False) as dead_bridge:
        dead_bridge.server_bind()
        failed = subprocess.run(train_command(tmp_path, dead_bridge.server_address[1]),
                                env=env, capture_output=True, text=True, timeout=60)
    assert failed.returncode != 0
    assert "Connection refused" in failed.stderr
    assert checkpoint.read_bytes() == before
