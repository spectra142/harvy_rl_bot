"""Base class for Harvy skills.

A skill is a small controller that translates high-level intent into low-level
actions. The RL agent decides which skill to activate; the skill decides the
movement/camera/attack/use details for a few ticks.
"""

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

import numpy as np


class BaseSkill(ABC):
    """Abstract skill controller."""

    def __init__(self, name: str):
        self.name = name
        self.active = False
        self.step_count = 0
        self.max_steps = 30

    def reset(self) -> None:
        self.active = False
        self.step_count = 0

    def activate(self) -> None:
        self.active = True
        self.step_count = 0

    @abstractmethod
    def can_use(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> bool:
        """Return True if this skill has a valid target/condition right now."""

    @abstractmethod
    def step(
        self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]
    ) -> Tuple[int, float, bool, Dict[str, Any]]:
        """Return (low_level_action_index, reward_modifier, skill_done, info)."""

    @staticmethod
    def yaw_error(obs: Dict[str, np.ndarray], dx: float, dz: float) -> float:
        """Signed degrees to turn so the bot faces (dx, dz); positive = turn left."""
        error = math.degrees(math.atan2(-dx, -dz)) - float(obs["self_yaw"][0])
        return (error + 180) % 360 - 180
