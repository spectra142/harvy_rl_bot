#!/usr/bin/env python3
"""Evaluation / benchmark runner for Harvy v2."""

import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from common.benchmarks import TASKS, Progress
from common.config import load_config
from env.minecraft_env import MinecraftEnv
from agent.ppo_agent import load_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def make_env(config: dict, eval_port):
    env_cfg = config["environment"]
    reward_cfg = config.get("rewards", {})
    return MinecraftEnv(
        host=env_cfg.get("host", "localhost"),
        port=eval_port,
        max_episode_steps=env_cfg.get("max_episode_steps", 6000),
        tcp_timeout=env_cfg.get("tcp_timeout", 30.0),
        reward_config=reward_cfg,
    )


def run_benchmark(
    env: MinecraftEnv,
    model,
    benchmark_name: str,
    n_episodes: int,
) -> Dict[str, Any]:
    cfg = TASKS[benchmark_name]
    env.max_episode_steps = cfg["max_steps"]
    logger.info("Running benchmark '%s': %s", benchmark_name, cfg["kind"])

    scores = []
    successes = []
    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        steps = 0
        max_steps = cfg["max_steps"]
        progress = Progress(benchmark_name, env, info, obs)

        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, _reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            progress.update(obs, info, terminated)
            if progress.value >= cfg["target"]:
                done = True
            steps += 1

        success = progress.finish()
        score = min(1, progress.value / cfg["target"])
        scores.append(score)
        successes.append(success)
        logger.info("  Episode %d/%d: steps=%d score=%.3f success=%s", ep + 1, n_episodes, steps, score, success)

    return {
        "benchmark": benchmark_name,
        "mean_score": float(np.mean(scores)),
        "success_rate": float(np.mean(successes)),
        "n_episodes": n_episodes,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Harvy v2")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model", type=str, required=True, help="Path to model.zip")
    parser.add_argument("--n_episodes", type=int, default=3)
    parser.add_argument("--output", type=str, default="./eval_results.json")
    parser.add_argument("--eval-port", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    train_port = int(config["environment"].get("port", 9876))
    port = args.eval_port if args.eval_port is not None else train_port + 1
    if port == train_port or not 1 <= port <= 65535 or args.n_episodes < 1:
        parser.error("Use a separate valid evaluation port and positive episode count")
    env = make_env(config, port)
    model = load_agent(args.model, env)
    if model is None:
        logger.error("Failed to load model: %s", args.model)
        sys.exit(1)

    results = {}
    try:
        for name in TASKS:
            results[name] = run_benchmark(env, model, name, args.n_episodes)
    finally:
        env.close()

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", args.output)
    logger.info("Overall: %s", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
