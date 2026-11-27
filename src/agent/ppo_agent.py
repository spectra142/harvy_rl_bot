"""PPO agent setup for Harvy v2."""

import os
from copy import deepcopy
from typing import Optional

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .networks import HarvyFeatureExtractor


def create_ppo_agent(
    env: gym.Env,
    tensorboard_log: str = "./logs/tensorboard",
    device: str = "auto",
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    verbose: int = 1,
    network=None,
    seed=None,
) -> PPO:
    """Create a PPO agent with the custom feature extractor."""

    network = network or {}
    policy_kwargs = dict(
        features_extractor_class=HarvyFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=network.get("features_dim", 256)),
        net_arch=dict(pi=network.get("policy_hidden", [256, 128]), vf=network.get("value_hidden", [256, 128])),
        activation_fn=torch.nn.ReLU,
    )

    os.makedirs(tensorboard_log, exist_ok=True)

    model = PPO(
        "MultiInputPolicy",
        env,
        policy_kwargs=policy_kwargs,
        seed=seed,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        tensorboard_log=tensorboard_log,
        device=device,
        verbose=verbose,
    )
    return model


def make_vec_env(env_fns: list, n_envs: int = 1):
    """Create a vectorized environment from a list of env factory functions."""
    if n_envs == 1:
        return DummyVecEnv(env_fns)

    def make_env(rank):
        def _init():
            env = env_fns[rank]()
            env = Monitor(env)
            return env

        return _init

    return SubprocVecEnv([make_env(i) for i in range(n_envs)])


def load_agent(path: str, env: gym.Env, device: str = "auto") -> Optional[PPO]:
    """Load a trained PPO checkpoint."""
    if not os.path.exists(path):
        print(f"Checkpoint not found: {path}")
        return None
    try:
        return PPO.load(path, env=env, device=device)
    except ValueError as exc:
        if "Observation spaces do not match" not in str(exc):
            raise
        # Only migrate the exact bounds used by the older Harvy encoder.
        legacy = deepcopy(env.observation_space)
        for key, high in (("voxel_grid", 255), ("entity_healths", 100)):
            space = legacy[key]
            legacy.spaces[key] = gym.spaces.Box(0, high, space.shape, dtype=space.dtype)
        if PPO.load(path, device=device).observation_space != legacy:
            raise
    return PPO.load(path, env=env, device=device,
                    custom_objects={"observation_space": env.observation_space})
