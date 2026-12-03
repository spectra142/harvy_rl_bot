"""Craft, eat, explore, shelter and the mission skills."""

import numpy as np

from env.action_space import ACTION_COUNT, ACTION_NAMES, LOW_LEVEL_ACTION_COUNT
from skills.craft_skill import CraftSkill
from skills.eat_skill import EatSkill
from skills.explore_skill import ExploreSkill
from skills.shelter_skill import ShelterSkill
from skills.mission_skills import HuntSkill, MineIronSkill, FarmSkill, SleepSkill, MineDiamondsSkill, FishSkill
from .test_skills import _obs_with_hostile


def raw(inventory=None, hotbar=None, held="air", block_names=None):
    return {"obs": {"self": {"inventory_counts": inventory or {}, "hotbar": hotbar or [], "held_item": held}},
            "block_names": block_names or {}}


def obs(food=20.0, position=(0.5, 64.0, 0.5), yaw=0.0):
    o = _obs_with_hostile(50.0)
    o.update(self_food=np.array([food], dtype=np.float32), self_yaw=np.array([yaw], dtype=np.float32),
             self_position=np.array(position, dtype=np.float32),
             env_on_ground=np.array([1.0], dtype=np.float32), env_in_water=np.array([0.0], dtype=np.float32),
             voxel_grid=np.zeros((11, 11, 7), dtype=np.float32))
    return o


def name(action):
    return ACTION_NAMES[action]


def test_action_space_has_fourteen_skills():
    assert ACTION_COUNT == LOW_LEVEL_ACTION_COUNT + 14
    assert ACTION_NAMES[-10:] == ["skill_craft", "skill_eat", "skill_explore", "skill_shelter", "skill_hunt",
                                  "skill_mine_iron", "skill_farm", "skill_sleep", "skill_mine_diamonds", "skill_fish"]


def test_craft_asks_for_next_tool_and_rewards_success():
    skill = CraftSkill()
    assert not skill.can_use(obs(), raw({"wooden_pickaxe": 1, "stone_pickaxe": 1, "iron_pickaxe": 1}))
    skill.activate()
    _a, _r, done, info = skill.step(obs(), raw({"wooden_pickaxe": 1}))
    assert info["command"] == {"mission": "stone_pickaxe"} and not done
    _a, reward, done, info = skill.step(obs(), raw({"wooden_pickaxe": 1, "stone_pickaxe": 1}))
    assert done and reward == 1.0 and info["action"] == "crafted"


def test_craft_penalises_failed_mission():
    skill = CraftSkill()
    skill.activate()
    skill.step(obs(), raw())
    _a, reward, done, _info = skill.step(obs(), raw())
    assert done and reward < 0


def test_eat_equips_food_then_eats_until_full():
    skill = EatSkill()
    hotbar = [None, None, "cooked_beef"]
    assert not skill.can_use(obs(food=20), raw(hotbar=hotbar))
    assert skill.can_use(obs(food=12), raw(hotbar=hotbar))
    skill.activate()
    assert name(skill.step(obs(food=12), raw(hotbar=hotbar))[0]) == "hotbar_3"
    assert name(skill.step(obs(food=12), raw(hotbar=hotbar, held="cooked_beef"))[0]) == "eat"
    _a, _r, done, info = skill.step(obs(food=18), raw(hotbar=hotbar, held="cooked_beef"))
    assert done and info["action"] == "ate"


def test_explore_turns_to_heading_then_runs_and_jumps_when_stuck():
    skill = ExploreSkill(seed=1)
    skill.activate()
    actions = []
    yaw = 0.0
    for _ in range(30):
        action, _r, _d, info = skill.step(obs(yaw=yaw), raw())
        actions.append(info["action"])
        if name(action) == "turn_left_15":
            yaw += 15
        elif name(action) == "turn_right_15":
            yaw -= 15
        else:
            break
    assert actions[-1] in ("run", "jump_obstacle")
    # Same position twice while running means blocked: jump.
    assert skill.step(obs(yaw=yaw), raw())[3]["action"] == "jump_obstacle"


def test_shelter_centres_before_digging():
    skill = ShelterSkill()
    skill.activate()
    _a, _r, _d, info = skill.step(obs(position=(0.9, 64, 0.5)), raw({"dirt": 5}))
    assert info["command"] == {"center": True}
    _a, _r, _d, info = skill.step(obs(position=(0.55, 64, 0.5)), raw({"dirt": 5}))
    assert info["action"] == "dig_down"


def test_shelter_digs_down_then_seals_above():
    skill = ShelterSkill()
    assert not skill.can_use(obs(), raw())
    inv = {"dirt": 5}
    assert skill.can_use(obs(), raw(inv))
    skill.activate()
    _a, _r, _d, info = skill.step(obs(position=(0.5, 64, 0.5)), raw(inv))
    assert info["action"] == "dig_down" and info["command"]["targetPos"] == [0, 63, 0]
    _a, _r, _d, info = skill.step(obs(position=(0.5, 63, 0.5)), raw(inv))
    assert info["command"]["targetPos"] == [0, 62, 0]
    skill.step(obs(position=(0.5, 62, 0.5)), raw(inv))
    _a, _r, _d, info = skill.step(obs(position=(0.5, 61, 0.5)), raw(inv, block_names={"0": "air"}))
    # The seal goes in the original ground layer (y 63), right above the head.
    assert info["action"] == "seal" and info["command"] == {"targetPos": [0, 63, 0], "material": "dirt"}
    sealed = obs(position=(0.5, 61, 0.5))
    sealed["voxel_grid"][5, 5, 5] = 10
    _a, _r, done, info = skill.step(sealed, raw(inv, block_names={"10": "dirt"}))
    assert done and info["action"] == "sealed"


def test_mission_skills_start_one_mission_and_reward_the_result():
    cases = [(HuntSkill(), {"mission": "food", "more": 2}, {"cooked_beef": 2}),
             (MineIronSkill(), {"mission": "iron_ingot", "more": 3}, {"iron_ingot": 3}),
             (FarmSkill(), {"mission": "bread", "more": 1}, {"bread": 1}),
             (MineDiamondsSkill(), {"mission": "diamond", "more": 1}, {"diamond": 1}),
             (FishSkill(), {"mission": "cod", "more": 3}, {"salmon": 1})]
    for skill, command, after in cases:
        skill.activate()
        _a, _r, done, info = skill.step(obs(food=10), raw())
        assert info["command"] == command and not done
        _a, reward, done, _ = skill.step(obs(food=10), raw(after))
        assert done and reward == 1.0
        skill.activate()
        skill.step(obs(food=10), raw())
        assert skill.step(obs(food=10), raw())[1] < 0  # nothing gained


def test_hunt_waits_for_hunger_and_sleep_for_night():
    assert not HuntSkill().can_use(obs(food=20), raw())
    assert HuntSkill().can_use(obs(food=12), raw())
    night, day = obs(), obs()
    night["env_time_of_day"] = np.array([18000.0], dtype=np.float32)
    day["env_time_of_day"] = np.array([1000.0], dtype=np.float32)
    sleep = SleepSkill()
    assert sleep.can_use(night, raw()) and not sleep.can_use(day, raw())
    sleep.activate()
    assert sleep.step(night, raw())[3]["command"] == {"mission": "sleep"}
    assert sleep.step(day, raw())[1] == 1.0  # woke up in the morning


def test_diamonds_need_an_iron_pickaxe():
    assert not MineDiamondsSkill().can_use(obs(), raw({"stone_pickaxe": 1}))
    assert MineDiamondsSkill().can_use(obs(), raw({"iron_pickaxe": 1}))


def test_fishing_needs_water_in_view():
    assert not FishSkill().can_use(obs(), raw(block_names={"1": "stone"}))
    assert FishSkill().can_use(obs(), raw(block_names={"1": "stone", "86": "water"}))
