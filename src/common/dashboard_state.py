"""Small, local-only data exchange between the trainer and its dashboard."""
import json
import os
import sqlite3
import time
from pathlib import Path


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False), encoding="utf8")
    os.replace(temp, path)


class TrainingFeed:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.db = sqlite3.connect(self.directory / "episodes.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS episodes(step INTEGER, reward REAL, seconds REAL)")
        self.last = 0
        self.started = None

    def update(self, step, info, raw, device):
        now = time.monotonic()
        if self.started is None or info["step"] == 1:
            self.started = now
        if info.get("termination_reason"):
            with self.db:
                self.db.execute("INSERT INTO episodes VALUES (?,?,?)",
                                (step, info["episode_reward"], now - self.started))
        if raw.get("terrain") or now - self.last >= 2 or info.get("termination_reason"):
            self.last = now
            frame = raw.get("terrain")
            if frame:
                write_json(self.directory / "terrain.json", dict(frame, position=raw["obs"]["self"]))
            write_json(self.directory / "live.json", {
                "step": step, "device": str(device), "time": time.time(),
                "self": raw["obs"]["self"], "voxels": raw["obs"]["voxel_grid"],
                "names": raw.get("block_names", {}), "environment": raw["obs"]["environment"],
                "entities": raw["obs"].get("nearby_entities", []),
            })
