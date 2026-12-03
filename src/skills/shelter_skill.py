"""Shelter skill: dig three blocks down and seal the hole above the head."""

from typing import Any, Dict, Tuple

import numpy as np

from .base_skill import BaseSkill
from env.action_space import ACTION_NAMES

SEAL_BLOCKS = ("dirt", "cobblestone", "cobbled_deepslate", "andesite", "diorite", "granite",
               "tuff", "stone", "netherrack", "oak_planks", "birch_planks", "spruce_planks")
OPEN = {"air", "cave_air", "short_grass", "tall_grass", None}
# Three deep puts the block above the head in the original ground layer, which
# has solid neighbours to place the seal against (two deep leaves open air).
DEPTH = 3


class ShelterSkill(BaseSkill):
    def __init__(self):
        super().__init__("shelter")
        self.max_steps = 80
        self.start_y = None
        self.center_tries = 0
        self._noop = ACTION_NAMES.index("noop")
        self._mine = ACTION_NAMES.index("mine")
        self._place = ACTION_NAMES.index("place_block")

    @staticmethod
    def _material(raw_obs: Dict[str, Any]):
        inventory = raw_obs.get("obs", {}).get("self", {}).get("inventory_counts", {})
        return next((b for b in SEAL_BLOCKS if inventory.get(b, 0) > 0), None)

    def activate(self) -> None:
        super().activate()
        self.start_y = None
        self.center_tries = 0

    def can_use(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> bool:
        return bool(obs["env_on_ground"][0]) and not bool(obs["env_in_water"][0]) and self._material(raw_obs) is not None

    def step(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> Tuple[int, float, bool, Dict[str, Any]]:
        self.step_count += 1
        position = np.asarray(obs["self_position"], dtype=float)
        feet = np.floor(position).astype(int)
        # Off-centre, the bot still stands on the neighbouring block after digging below.
        off_centre = np.abs(position[[0, 2]] - feet[[0, 2]] - 0.5).max() > 0.2
        if self.start_y is None and off_centre and self.center_tries < 3:
            self.center_tries += 1
            return self._noop, 0.0, False, {"action": "center", "command": {"center": True}}
        if self.start_y is None:
            self.start_y = int(feet[1])
        if self.start_y - feet[1] < DEPTH:
            return self._mine, 0.0, False, {"action": "dig_down", "command": {"targetPos": (feet + [0, -1, 0]).tolist()}}
        # Voxel grid index (5, 5, 3) is the feet block; +2 in y is just above the head.
        above = raw_obs.get("block_names", {}).get(str(int(obs["voxel_grid"][5, 5, 5])))
        if above not in OPEN:
            return self._noop, 0.0, True, {"action": "sealed"}
        material = self._material(raw_obs)
        if material is None:
            return self._noop, 0.0, True, {"action": "no_blocks"}
        return self._place, 0.0, False, {"action": "seal", "command": {"targetPos": (feet + [0, 2, 0]).tolist(), "material": material}}
