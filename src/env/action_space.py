"""Low-level discrete action space for Harvy v2.

Includes low-level actions plus skill-selection actions.
"""

import gymnasium as gym
from typing import Any, Dict, Optional

# Low-level actions.
LOW_LEVEL_ACTION_NAMES = [
    # Movement (0-7)
    "noop",
    "move_forward",
    "move_back",
    "strafe_left",
    "strafe_right",
    "jump",
    "jump_forward",
    "sprint_forward",
    # Camera (8-13)
    "turn_left_15",
    "turn_right_15",
    "turn_left_45",
    "turn_right_45",
    "look_up_15",
    "look_down_15",
    # Interaction (14-18)
    "attack",
    "mine",
    "use",
    "place_block",
    "eat",
    # Hotbar (19-27)
    "hotbar_1",
    "hotbar_2",
    "hotbar_3",
    "hotbar_4",
    "hotbar_5",
    "hotbar_6",
    "hotbar_7",
    "hotbar_8",
    "hotbar_9",
]

LOW_LEVEL_ACTION_COUNT = len(LOW_LEVEL_ACTION_NAMES)

# Skill actions appended after low-level actions.
# Order must match the skill list in MinecraftEnv. Adding a skill changes the
# action space, so older checkpoints cannot be loaded.
SKILL_ACTION_NAMES = [
    "skill_combat",
    "skill_build",
    "skill_gather",
    "skill_flee",
    "skill_craft",
    "skill_eat",
    "skill_explore",
    "skill_shelter",
    "skill_hunt",
    "skill_mine_iron",
    "skill_farm",
    "skill_sleep",
    "skill_mine_diamonds",
    "skill_fish",
]

SKILL_ACTION_COUNT = len(SKILL_ACTION_NAMES)
ACTION_NAMES = LOW_LEVEL_ACTION_NAMES + SKILL_ACTION_NAMES
ACTION_COUNT = len(ACTION_NAMES)


def is_skill_action(action_idx: int) -> bool:
    return action_idx >= LOW_LEVEL_ACTION_COUNT


# Fields each low-level action sets on top of the all-zero noop command.
_ACTION_FIELDS = {
    "noop": {},
    "move_forward": {"forward": 1},
    "move_back": {"back": 1},
    "strafe_left": {"left": 1},
    "strafe_right": {"right": 1},
    "jump": {"jump": 1},
    "jump_forward": {"forward": 1, "jump": 1},
    "sprint_forward": {"forward": 1, "sprint": 1},
    "turn_left_15": {"yaw_delta": 15},
    "turn_right_15": {"yaw_delta": -15},
    "turn_left_45": {"yaw_delta": 45},
    "turn_right_45": {"yaw_delta": -45},
    "look_up_15": {"pitch_delta": 15},
    "look_down_15": {"pitch_delta": -15},
    "attack": {"attack": 1},
    "mine": {"mine": 1},
    "use": {"use": 1},
    "place_block": {"place_block": 1},
    "eat": {"eat": 1},
    **{f"hotbar_{i}": {"hotbar": i - 1} for i in range(1, 10)},
}


def action_index_to_command(action_idx: int) -> Dict[str, Any]:
    """Convert a discrete action index to the low-level JSON command.

    Skill actions (and out-of-range indices) return a noop; the skill executor
    resolves the actual low-level action.
    """
    action_idx = int(action_idx)
    if action_idx < 0 or action_idx >= LOW_LEVEL_ACTION_COUNT:
        return _noop_command()
    return {**_noop_command(), **_ACTION_FIELDS[ACTION_NAMES[action_idx]]}


def _noop_command() -> Dict[str, Any]:
    return {
        "forward": 0,
        "back": 0,
        "left": 0,
        "right": 0,
        "jump": 0,
        "sneak": 0,
        "sprint": 0,
        "attack": 0,
        "mine": 0,
        "use": 0,
        "place_block": 0,
        "eat": 0,
        "hotbar": None,
        "yaw_delta": 0,
        "pitch_delta": 0,
    }


def get_action_space() -> gym.spaces.Discrete:
    return gym.spaces.Discrete(ACTION_COUNT)


# Dashboard control keys (bot/dashboard.html) -> low-level action names.
_KEY_ACTIONS = [
    ("attack", "attack"), ("mine", "mine"), ("use", "use"),
    ("place", "place_block"), ("eat", "eat"),
    ("turn_left", "turn_left_15"), ("turn_right", "turn_right_15"),
    ("look_up", "look_up_15"), ("look_down", "look_down_15"),
    ("back", "move_back"), ("left", "strafe_left"), ("right", "strafe_right"),
    *((f"hotbar_{i}", f"hotbar_{i}") for i in range(1, 10)),
]


def human_action(keys, tick: int) -> Optional[int]:
    """Map held dashboard keys to one low-level action index (None when idle).

    The policy takes one action per tick, so a human holding several keys
    cycles through them tick by tick. That keeps every demonstration inside
    the action space the policy can actually imitate.
    """
    keys = set(keys)
    names = [name for key, name in _KEY_ACTIONS if key in keys]
    if "forward" in keys:
        names.append("jump_forward" if "jump" in keys else "sprint_forward" if "sprint" in keys else "move_forward")
    elif "jump" in keys:
        names.append("jump")
    if not names:
        return None
    return ACTION_NAMES.index(names[tick % len(names)])
