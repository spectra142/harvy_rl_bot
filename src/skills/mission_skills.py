"""Skills that hand a whole job to the bot's mission planner.

Each starts one mission (hunt and cook food, fish, mine iron, mine diamonds,
farm, go home and sleep). The mission checks the inventory and nearby chests first and only
gathers what is missing. While it runs the environment pauses the policy, as
during a takeover; when it ends, the skill rewards the policy if it worked.
"""

from typing import Any, Dict, Tuple

import numpy as np

from .base_skill import BaseSkill
from env.action_space import ACTION_NAMES

COOKED_FOODS = ("cooked_beef", "cooked_porkchop", "cooked_chicken", "cooked_mutton",
                "cooked_cod", "cooked_salmon", "bread", "baked_potato")
NIGHT = (12500, 23500)


def _inventory(raw_obs: Dict[str, Any]) -> Dict[str, int]:
    return raw_obs.get("obs", {}).get("self", {}).get("inventory_counts", {})


class MissionSkill(BaseSkill):
    command: Dict[str, Any] = {}
    counts: Tuple[str, ...] = ()  # success means holding more of these than before

    def __init__(self, name: str):
        super().__init__(name)
        self.max_steps = 3
        self.before = None
        self._noop = ACTION_NAMES.index("noop")

    def activate(self) -> None:
        super().activate()
        self.before = None

    def can_use(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> bool:
        return True

    def held(self, raw_obs: Dict[str, Any]) -> int:
        inventory = _inventory(raw_obs)
        return sum(inventory.get(name, 0) for name in self.counts)

    def succeeded(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> bool:
        return self.held(raw_obs) > self.before

    def step(self, obs: Dict[str, np.ndarray], raw_obs: Dict[str, Any]) -> Tuple[int, float, bool, Dict[str, Any]]:
        self.step_count += 1
        if self.before is None:
            self.before = self.held(raw_obs)
            return self._noop, 0.0, False, {"action": f"start_{self.name}", "command": dict(self.command)}
        ok = self.succeeded(obs, raw_obs)
        return self._noop, (1.0 if ok else -0.1), True, {"action": "mission_done" if ok else "mission_failed"}


class HuntSkill(MissionSkill):
    """Kill a nearby animal and cook its meat (or cook raw meat already carried)."""
    command = {"mission": "food", "more": 2}
    counts = COOKED_FOODS

    def __init__(self):
        super().__init__("hunt")

    def can_use(self, obs, raw_obs) -> bool:
        return float(obs["self_food"][0]) <= 16


class FishSkill(MissionSkill):
    """Catch three fish with a rod (making one if needed) from water in view."""
    command = {"mission": "cod", "more": 3}
    counts = ("cod", "salmon")

    def __init__(self):
        super().__init__("fish")

    def can_use(self, obs, raw_obs) -> bool:
        return "water" in raw_obs.get("block_names", {}).values()


class MineIronSkill(MissionSkill):
    """Find iron ore, mine it, and smelt three iron ingots."""
    command = {"mission": "iron_ingot", "more": 3}
    counts = ("iron_ingot",)

    def __init__(self):
        super().__init__("mine_iron")


class MineDiamondsSkill(MissionSkill):
    """Dig down to diamond level, mine a diamond, and climb back up."""
    command = {"mission": "diamond", "more": 1}
    counts = ("diamond",)

    def __init__(self):
        super().__init__("mine_diamonds")

    def can_use(self, obs, raw_obs) -> bool:
        inventory = _inventory(raw_obs)
        return any(inventory.get(p, 0) for p in ("iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe"))


class FarmSkill(MissionSkill):
    """Harvest ripe wheat, replant it, and bake bread."""
    command = {"mission": "bread", "more": 1}
    counts = ("bread",)

    def __init__(self):
        super().__init__("farm")


class SleepSkill(MissionSkill):
    """Walk home and sleep through the night."""
    command = {"mission": "sleep"}

    def __init__(self):
        super().__init__("sleep")

    def can_use(self, obs, raw_obs) -> bool:
        return NIGHT[0] < float(obs["env_time_of_day"][0]) < NIGHT[1]

    def succeeded(self, obs, raw_obs) -> bool:
        return not self.can_use(obs, raw_obs)  # it is morning
