"""Building skill controller.

Reads a simple JSON schematic and executes placement steps. Each step either
moves toward the next target position, faces it, or places a block.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .base_skill import BaseSkill
from env.action_space import ACTION_NAMES


class BuildSkill(BaseSkill):
    """Build a small structure from a schematic."""

    def __init__(self, schematic_path: str = None):
        super().__init__("build")
        self.schematic_path = Path(schematic_path) if schematic_path else Path(__file__).resolve().parents[2] / "schematics/wall_4x4.json"
        self.schematic: List[Dict[str, Any]] = []
        self.target_index = 0
        self.origin = None
        self.max_steps = 200
        self._load_schematic()

        self._noop = ACTION_NAMES.index("noop")
        self._forward = ACTION_NAMES.index("move_forward")
        self._back = ACTION_NAMES.index("move_back")
        self._left = ACTION_NAMES.index("strafe_left")
        self._right = ACTION_NAMES.index("strafe_right")
        self._place = ACTION_NAMES.index("place_block")
        self._turn_left_15 = ACTION_NAMES.index("turn_left_15")
        self._turn_right_15 = ACTION_NAMES.index("turn_right_15")

    def _load_schematic(self) -> None:
        if not self.schematic_path.exists():
            self.schematic = []
            return
        with open(self.schematic_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.schematic = data.get("blocks", [])

    def reset(self) -> None:
        super().reset()
        self.target_index = 0
        self.origin = None

    def activate(self) -> None:
        super().activate()
        self.target_index = 0
        self.origin = None

    def can_use(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> bool:
        return len(self.schematic) > 0 and self._has_materials(obs)

    def _has_materials(self, obs: Dict[str, np.ndarray]) -> bool:
        from env.observation import ITEM_TO_ID
        material = self.schematic[0]["block"]
        idx = ITEM_TO_ID.get(material)
        return idx is not None and obs["inventory"][idx] > 0

    def step(
        self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]
    ) -> Tuple[int, float, bool, Dict[str, Any]]:
        self.step_count += 1
        info = {"target_block": None, "action": "noop"}

        if self.target_index >= len(self.schematic):
            info["action"] = "done"
            return self._noop, 0.0, True, info

        block = self.schematic[self.target_index]
        info["target_block"] = block
        position = np.floor(obs["self_position"]).astype(int)
        if self.origin is None:
            self.origin = position.copy()
        target = self.origin + [block["dx"], block["dy"], block["dz"]]
        target_pos = target - position
        dx, dy, dz = target_pos
        if abs(dx) <= 5 and abs(dz) <= 5 and abs(dy) <= 3:
            state = int(obs["voxel_grid"][dx+5, dz+5, dy+3])
            if raw_obs.get("block_names", {}).get(str(state)) == block["block"]:
                self.target_index += 1
                return self._noop, 0.0, False, info
        dist = float(np.linalg.norm(target_pos))
        # Face target horizontally.
        yaw_error = self._yaw_error_to_point(obs, target_pos[0], target_pos[2])
        if abs(yaw_error) > 10:
            info["action"] = "face"
            return self._turn_left_15 if yaw_error > 0 else self._turn_right_15, -0.01, False, info

        if dist > 3.5:
            info["action"] = "approach"
            return self._forward, -0.01, False, info
        info["command"] = {"targetPos": target.tolist(), "material": block["block"]}
        info["action"] = "place"
        return self._place, 0.0, False, info

    def _yaw_error_to_point(self, obs: Dict[str, np.ndarray], dx: float, dz: float) -> float:
        yaw_to_target = math.degrees(math.atan2(-dx, -dz))
        self_yaw = float(obs["self_yaw"][0])
        error = yaw_to_target - self_yaw
        while error > 180:
            error -= 360
        while error < -180:
            error += 360
        return error
