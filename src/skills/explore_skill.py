"""Explore skill: pick a random heading and run that way for a few seconds."""

from typing import Any, Dict, Tuple

import numpy as np

from .base_skill import BaseSkill
from env.action_space import ACTION_NAMES


class ExploreSkill(BaseSkill):
    def __init__(self, seed=None):
        super().__init__("explore")
        self.max_steps = 60
        self.rng = np.random.default_rng(seed)
        self.heading = None
        self.last_position = None
        self._sprint = ACTION_NAMES.index("sprint_forward")
        self._jump_forward = ACTION_NAMES.index("jump_forward")
        self._turn_left = ACTION_NAMES.index("turn_left_15")
        self._turn_right = ACTION_NAMES.index("turn_right_15")

    def activate(self) -> None:
        super().activate()
        self.heading = None
        self.last_position = None

    def can_use(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> bool:
        return True

    def step(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> Tuple[int, float, bool, Dict[str, Any]]:
        self.step_count += 1
        if self.heading is None:
            angle = self.rng.uniform(0, 2 * np.pi)
            self.heading = (float(np.cos(angle)), float(np.sin(angle)))
        error = self.yaw_error(obs, *self.heading)
        position = np.asarray(obs["self_position"], dtype=float)
        moved = self.last_position is None or np.linalg.norm(position - self.last_position) > 0.05
        self.last_position = position
        if abs(error) > 15:
            return (self._turn_left if error > 0 else self._turn_right), 0.0, False, {"action": "face_heading"}
        # Not moving while running forward means something is in the way.
        if not moved:
            return self._jump_forward, 0.0, False, {"action": "jump_obstacle"}
        return self._sprint, 0.0, False, {"action": "run"}
