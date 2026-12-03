"""Eat skill: switch to food in the hotbar and eat until hunger goes up."""

from typing import Any, Dict, Tuple

import numpy as np

from .base_skill import BaseSkill
from env.action_space import ACTION_NAMES

# shortcut: common safe foods; Python has no item registry. Add names as needed.
FOODS = {
    "apple", "bread", "baked_potato", "carrot", "golden_carrot", "golden_apple", "melon_slice",
    "sweet_berries", "cookie", "pumpkin_pie", "beetroot", "mushroom_stew", "rabbit_stew",
    "beef", "porkchop", "mutton", "cod", "salmon", "rabbit", "dried_kelp",
    "cooked_beef", "cooked_porkchop", "cooked_chicken", "cooked_mutton", "cooked_cod",
    "cooked_salmon", "cooked_rabbit",
}


class EatSkill(BaseSkill):
    def __init__(self):
        super().__init__("eat")
        self.max_steps = 45  # eating takes 32 ticks
        self.start_food = None
        self._noop = ACTION_NAMES.index("noop")
        self._eat = ACTION_NAMES.index("eat")
        self._hotbar = [ACTION_NAMES.index(f"hotbar_{i}") for i in range(1, 10)]

    @staticmethod
    def _food_slot(raw_obs: Dict[str, Any]):
        hotbar = raw_obs.get("obs", {}).get("self", {}).get("hotbar", [])
        return next((i for i, name in enumerate(hotbar) if name in FOODS), None)

    def activate(self) -> None:
        super().activate()
        self.start_food = None

    def can_use(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> bool:
        return float(obs["self_food"][0]) < 20 and self._food_slot(raw_obs) is not None

    def step(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> Tuple[int, float, bool, Dict[str, Any]]:
        self.step_count += 1
        food = float(obs["self_food"][0])
        if self.start_food is None:
            self.start_food = food
        if food > self.start_food:
            return self._noop, 0.0, True, {"action": "ate"}
        if raw_obs.get("obs", {}).get("self", {}).get("held_item") not in FOODS:
            slot = self._food_slot(raw_obs)
            if slot is None:
                return self._noop, 0.0, True, {"action": "no_food"}
            return self._hotbar[slot], 0.0, False, {"action": "equip_food"}
        return self._eat, 0.0, False, {"action": "eat"}
