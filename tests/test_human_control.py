"""Dashboard takeover: key mapping, policy pause, and learning from demonstrations."""

import json
from unittest.mock import MagicMock, patch

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import PPO

from agent.callbacks import DemoLearner
from agent.networks import HarvyFeatureExtractor
from env.action_space import ACTION_NAMES, get_action_space, human_action
from env.minecraft_env import MinecraftEnv
from env.observation import build_observation, get_observation_space
from .test_env_mock import _mock_obs_response


def names(keys, ticks=1):
    return [ACTION_NAMES[human_action(keys, t)] for t in range(ticks)]


def test_human_action_mapping():
    assert human_action([], 0) is None
    assert human_action(["not_a_key"], 0) is None
    assert names(["forward"]) == ["move_forward"]
    assert names(["forward", "jump"]) == ["jump_forward"]
    assert names(["forward", "sprint"]) == ["sprint_forward"]
    assert names(["hotbar_3"]) == ["hotbar_3"]
    # Several held keys share ticks instead of dropping one.
    assert sorted(names(["forward", "turn_left"], ticks=2)) == ["move_forward", "turn_left_15"]


def response(mode="bot", keys=(), **extra):
    return {**_mock_obs_response(), "control": {"mode": mode, "keys": list(keys)}, **extra}


def run_env(responses):
    env = MinecraftEnv(host="localhost", port=9876)
    sock = MagicMock()
    sock.recv.side_effect = [(json.dumps(r) + "\n").encode() for r in responses]
    env.sock = sock
    with patch.object(env, "_connect"), patch("env.minecraft_env.time.sleep"):
        env.reset()
        result = env.step(ACTION_NAMES.index("noop"))
    sent = [json.loads(c.args[0]) for c in sock.sendall.call_args_list]
    return env, result, sent


def test_takeover_pauses_policy_and_records_demonstrations():
    env, (_obs, _reward, terminated, _trunc, info), sent = run_env([
        response(),                                   # reset
        response("takeover", ["forward"]),            # policy step; human grabs control
        response("takeover", []),                     # human idle tick: not recorded
        response("manual", ["attack"]),
        response("bot"),                              # control handed back
    ])
    demos = info["demonstrations"]
    assert [ACTION_NAMES[a] for _, a in demos] == ["move_forward", "attack"]
    assert not terminated
    assert env.current_step == 1  # human ticks are not PPO steps
    assert env.demo_count == 2
    human_msgs = [m for m in sent if m.get("status", {}).get("action") in ("takeover", "manual")]
    assert [m["action"]["forward"] for m in human_msgs] == [1, 0, 0]
    assert human_msgs[2]["action"]["attack"] == 1


def test_human_death_ends_episode_without_penalising_policy():
    _env, (_obs, reward, terminated, _trunc, _info), _ = run_env([
        response(),
        response("manual", ["forward"]),
        response("manual", ["forward"], terminated=True, reward_signal={"alive_tick": 1, "death": 1}),
    ])
    assert terminated
    assert reward > -1  # the death penalty belongs to the human's ticks


def test_step_waits_for_bot_reconnect():
    _env, (_obs, _r, terminated, _t, _info), sent = run_env([
        response(),
        {"error": "bot_not_ready"},
        response(),
    ])
    assert not terminated
    assert len([m for m in sent if "action" in m]) == 2  # same action resent


class StubEnv(gym.Env):
    observation_space = get_observation_space()
    action_space = get_action_space()


def test_demo_learner_moves_policy_toward_human_actions():
    th.manual_seed(0)
    rng = np.random.default_rng(0)
    model = PPO("MultiInputPolicy", StubEnv(), n_steps=8, batch_size=8, device="cpu", seed=0,
                policy_kwargs={"features_extractor_class": HarvyFeatureExtractor})
    mine = ACTION_NAMES.index("mine")

    def state():
        raw = _mock_obs_response()
        raw["obs"]["self"].update(position=[float(rng.uniform(-300, 300)), 64.0, float(rng.uniform(-300, 300))],
                                  yaw=float(rng.uniform(-180, 180)))
        return build_observation(raw)

    demos = [(state(), mine) for _ in range(100)]  # ~5 s of a human holding "mine"
    unseen = [state() for _ in range(50)]

    def prob_of_mine():
        obs, _ = model.policy.obs_to_tensor({k: np.stack([o[k] for o in unseen]) for k in unseen[0]})
        with th.no_grad():
            _, log_prob, _ = model.policy.evaluate_actions(obs, th.full((len(unseen),), mine))
        return log_prob.exp().mean().item()

    lr_before = model.policy.optimizer.param_groups[0]["lr"]
    before = prob_of_mine()
    stats = DemoLearner(seed=0).learn(model, demos)
    assert stats["session"] == 100 and stats["updates"] == 20
    assert prob_of_mine() > before * 3  # generalises to states the human never visited
    assert model.policy.optimizer.param_groups[0]["lr"] == lr_before
    assert not model.policy.training
