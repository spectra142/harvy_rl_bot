import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from server import Console, ROOT
from common.dashboard_state import TrainingFeed


def test_bridge_settings_persist_and_reject_shared_port(tmp_path):
    app = Console(tmp_path, ROOT / "configs/default.yaml")
    try:
        with pytest.raises(ValueError, match="different bridge ports"):
            app.save_settings(dict(app.settings, evalPort=app.settings["trainPort"]))
        app.save_settings(dict(app.settings, evaluationWorld="Birch valley"))
    finally:
        app.lockfile.close()
    reopened = Console(tmp_path, ROOT / "configs/default.yaml")
    try:
        assert reopened.state()["settings"]["evaluationWorld"] == "Birch valley"
    finally:
        reopened.lockfile.close()


def test_chart_uses_completed_episodes_and_world_frame(tmp_path, monkeypatch):
    app = Console(tmp_path, ROOT / "configs/default.yaml")
    feed = TrainingFeed(tmp_path)
    raw = {"obs": {"self": {"health": 20}, "voxel_grid": "frame", "environment": {}},
           "terrain": {"width": 33, "height": 21, "voxels": "wide", "names": {}}}
    times = iter([100, 104, 108, 116])
    monkeypatch.setattr("common.dashboard_state.time.monotonic", lambda: next(times))
    try:
        for i, reward in enumerate([3, 7]):
            feed.update(2*i+1, {"step": 1}, raw, "cpu")
            feed.update(2*i+2, {"step": 2, "termination_reason": "death",
                                "episode_reward": reward}, raw, "cpu")
        state = app.state()
        assert state["trend"] == [[2, 3], [4, 5]]
        assert state["survival"] == 6
        assert state["live"]["step"] == 4
        assert state["terrain"]["voxels"] == "wide"
    finally:
        feed.db.close()
        app.lockfile.close()


def test_corrupt_final_checkpoint_does_not_break_dashboard(tmp_path):
    import zipfile

    app = Console(tmp_path, ROOT / "configs/default.yaml")
    try:
        retained = app.ckpts / "harvy_64_steps.zip"
        with zipfile.ZipFile(retained, "w") as archive:
            archive.writestr("data", '{"num_timesteps": 64}')
            archive.writestr("policy.pth", "fixture")
        (app.ckpts / "final_model.zip").write_bytes(b"incomplete")
        (app.ckpts / "harvy_invalid_steps.zip").write_bytes(b"bad name")
        assert app.checkpoints() == [retained]
        assert [item["step"] for item in app.state()["checkpoints"]] == [64]
    finally:
        app.lockfile.close()
