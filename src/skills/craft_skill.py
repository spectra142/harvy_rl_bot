"""Craft skill: ask the bot to run a mission for the next pickaxe it lacks.

The mission planner on the Node side mines, crafts and smelts. While it runs,
the environment pauses the policy (as during a takeover); when it ends, this
skill rewards the policy if the tool arrived, so upgrading can be learned.
"""

from typing import Any, Dict, Tuple

import numpy as np

from .base_skill import BaseSkill
from env.action_space import ACTION_NAMES

TOOL_LADDER = ("wooden_pickaxe", "stone_pickaxe", "iron_pickaxe")


class CraftSkill(BaseSkill):
    def __init__(self):
        super().__init__("craft")
        self.max_steps = 3
        self.target = None
        self._noop = ACTION_NAMES.index("noop")

    @staticmethod
    def _next_tool(raw_obs: Dict[str, Any]):
        inventory = raw_obs.get("obs", {}).get("self", {}).get("inventory_counts", {})
        return next((tool for tool in TOOL_LADDER if not inventory.get(tool)), None)

    def activate(self) -> None:
        super().activate()
        self.target = None

    def can_use(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> bool:
        return self._next_tool(raw_obs) is not None

    def step(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> Tuple[int, float, bool, Dict[str, Any]]:
        self.step_count += 1
        if self.target is None:
            self.target = self._next_tool(raw_obs)
            if self.target is None:
                return self._noop, 0.0, True, {"action": "nothing_to_craft"}
            return self._noop, 0.0, False, {"action": f"get_{self.target}", "command": {"mission": self.target}}
        got = raw_obs.get("obs", {}).get("self", {}).get("inventory_counts", {}).get(self.target, 0) > 0
        return self._noop, (1.0 if got else -0.1), True, {"action": "crafted" if got else "mission_failed"}
