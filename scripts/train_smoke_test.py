#!/usr/bin/env python3
"""Exercise Harvy's CLI, real PPO, and save/resume against a local fake bridge."""

import base64
import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from env.observation import VOXEL_SHAPE

ROLLOUT_STEPS = 64


class MockBridge(socketserver.StreamRequestHandler):
    def handle(self):
        voxels = base64.b64encode(np.zeros(VOXEL_SHAPE, dtype="<u2").tobytes()).decode()
        for line in self.rfile:
            req = json.loads(line)
            if req.get("query") == "hostile_kills":
                self.wfile.write(b'{"kills":0}\n')
                continue
            step = req.get("seq", 0)
            is_action = "action" in req
            response = {
                "obs": {
                    "self": {
                        "health": 20, "food": 20, "armor": 0,
                        "position": [step / 32, 64, 0],
                        "yaw": 0, "pitch": 0, "held_item": "air",
                        "inventory_counts": {"oak_log": min(step, 8)},
                    },
                    "nearby_entities": [], "voxel_grid": voxels,
                    "environment": {"time_of_day": 6000, "on_ground": True},
                },
                "reward_signal": {"alive_tick": int(is_action), "item_mined": int(is_action)},
                "terminated": False, "overridden": False,
            }
            self.wfile.write((json.dumps(response) + "\n").encode())


@contextmanager
def mock_bridge():
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), MockBridge) as bridge:
        worker = threading.Thread(target=bridge.serve_forever, daemon=True)
        worker.start()
        try:
            yield bridge.server_address[1]
        finally:
            bridge.shutdown()
            worker.join()


def train_command(work: Path, port: int) -> list[str]:
    config = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    config["environment"].update(host="127.0.0.1", port=port, max_episode_steps=16, tcp_timeout=3)
    config["owner"]["name"] = ""
    config["training"].update(
        n_steps=ROLLOUT_STEPS, batch_size=ROLLOUT_STEPS, n_epochs=1, checkpoint_freq=ROLLOUT_STEPS,
    )
    config_path = work / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return [
        sys.executable, str(ROOT / "src/train.py"), "--config", str(config_path),
        "--output_dir", str(work / "out"), "--memory_dir", str(work / "memory"),
        "--total_timesteps", str(ROLLOUT_STEPS), "--device", "cpu",
    ]


def smoke(work: Path, port: int) -> Path:
    process_env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    command = train_command(work, port)
    checkpoint_dir = work / "out" / "checkpoints"
    final = checkpoint_dir / "final_model.zip"
    initial_weights = None
    initial_updates = 0
    for cumulative in (ROLLOUT_STEPS, 2 * ROLLOUT_STEPS):
        result = subprocess.run(
            command, env=process_env, capture_output=True, text=True, timeout=180,
        )
        if result.returncode:
            raise RuntimeError(f"Training failed ({result.returncode}):\n{result.stdout}\n{result.stderr}")
        model = PPO.load(final, device="cpu")
        if model.num_timesteps != cumulative or model._n_updates <= initial_updates:
            raise RuntimeError("Checkpoint did not record the expected steps and PPO updates")
        weights = list(model.policy.state_dict().values())
        if not all(torch.isfinite(value).all() for value in weights):
            raise RuntimeError("Non-finite policy parameters after PPO update")
        if initial_weights is not None and all(torch.equal(a, b) for a, b in zip(initial_weights, weights)):
            raise RuntimeError("Resumed training did not change policy parameters")
        if not model.policy.optimizer.state_dict()["state"]:
            raise RuntimeError("Checkpoint did not restore optimizer state")
        if not (checkpoint_dir / f"harvy_{cumulative}_steps.zip").is_file():
            raise RuntimeError(f"Periodic checkpoint missing at {cumulative} steps")
        initial_weights, initial_updates = weights, model._n_updates
        print(f"PASS: {cumulative} cumulative steps, finite parameters, restored optimizer", flush=True)
    return final


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="harvy-smoke-") as directory, mock_bridge() as port:
        smoke(Path(directory), port)
    print("PASS: local simulated bridge save/resume; no Minecraft server was contacted")


if __name__ == "__main__":
    main()
