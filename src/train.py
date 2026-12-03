#!/usr/bin/env python3
"""Training entry point for Harvy RL Bot v2."""

import sys
import argparse
from contextlib import ExitStack
import logging
from pathlib import Path

import torch

# Add src to path for direct execution.
sys.path.insert(0, str(Path(__file__).parent))

from common.config import load_config
from env.minecraft_env import MinecraftEnv
from env.coach import Coach
from agent.ppo_agent import create_ppo_agent, make_vec_env, load_agent
from agent.callbacks import DemoLearner, HarvyTrainingCallback, find_latest_checkpoint, save_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Harvy RL Bot v2")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./checkpoints",
        help="Directory for checkpoints and logs",
    )
    parser.add_argument(
        "--total_timesteps",
        type=int,
        default=None,
        help="Override total training timesteps",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (cpu/cuda/auto). Overrides config.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="auto",
        help="Path to checkpoint to resume from, or 'auto' for latest, or 'none'",
    )
    parser.add_argument(
        "--n_envs",
        type=int,
        default=1,
        help="Number of parallel environments",
    )
    return parser.parse_args()


def make_env(config: dict, rank: int = 0):
    """Factory for a single MinecraftEnv."""
    env_cfg = config["environment"]
    reward_cfg = config.get("rewards", {})

    def _init():
        coach_cfg = dict(config.get("coach") or {})
        coach = Coach(**coach_cfg) if coach_cfg.pop("enabled", False) else None
        env = MinecraftEnv(
            host=env_cfg.get("host", "localhost"),
            port=env_cfg.get("port", 9876) + rank,
            max_episode_steps=env_cfg.get("max_episode_steps", 6000),
            tcp_timeout=env_cfg.get("tcp_timeout", 30.0),
            reward_config=reward_cfg,
            render_mode=env_cfg.get("render_mode", None),
            coach=coach,
        )
        return env

    return _init


def resolve_resume_path(resume_arg: str, ckpt_dir: Path) -> str | None:
    if resume_arg == "none":
        return None
    if resume_arg == "auto":
        latest = find_latest_checkpoint(str(ckpt_dir))
        return latest
    return resume_arg


def main():
    args = parse_args()
    if args.n_envs < 1 or (args.total_timesteps is not None and args.total_timesteps < 1):
        raise SystemExit("--n_envs and --total_timesteps must be positive")
    config = load_config(args.config)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    tb_dir = log_dir / "tensorboard"
    tb_dir.mkdir(exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    with ExitStack() as stack:
        train_cfg = config["training"]
        total_timesteps = train_cfg["total_timesteps"] if args.total_timesteps is None else args.total_timesteps
        device = args.device or train_cfg.get("device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Creating %d environment(s)", args.n_envs)
        if args.n_envs == 1:
            env = make_env(config, 0)()
        else:
            env = make_vec_env(
                [make_env(config, i) for i in range(args.n_envs)],
                n_envs=args.n_envs,
            )

        stack.callback(env.close)
        resume_path = resolve_resume_path(args.resume, ckpt_dir)
        model = None
        if resume_path:
            logger.info("Resuming from %s", resume_path)
            model = load_agent(resume_path, env, device=device)
            if model is None:
                raise FileNotFoundError(resume_path)

        if model is None:
            logger.info("Creating new PPO agent")
            model = create_ppo_agent(
                env=env,
                network=config.get("network"),
                tensorboard_log=str(tb_dir),
                device=device,
                learning_rate=train_cfg.get("learning_rate", 3e-4),
                n_steps=train_cfg.get("n_steps", 2048),
                batch_size=train_cfg.get("batch_size", 64),
                n_epochs=train_cfg.get("n_epochs", 4),
                gamma=train_cfg.get("gamma", 0.99),
                gae_lambda=train_cfg.get("gae_lambda", 0.95),
                clip_range=train_cfg.get("clip_range", 0.2),
                ent_coef=train_cfg.get("ent_coef", 0.01),
                vf_coef=train_cfg.get("vf_coef", 0.5),
                max_grad_norm=train_cfg.get("max_grad_norm", 0.5),
                verbose=train_cfg.get("verbose", 1),
            )

        checkpoint_freq = train_cfg.get("checkpoint_freq", 100_000)
        dash_cfg = config.get("dashboard") or {}
        callback = HarvyTrainingCallback(
            checkpoint_dir=str(ckpt_dir),
            checkpoint_freq=checkpoint_freq,
            demo_learner=DemoLearner(
                epochs=dash_cfg.get("demo_epochs", 10),
                batch_size=dash_cfg.get("demo_batch_size", 64),
                max_demos=dash_cfg.get("max_demos", 20_000),
                learning_rate=float(dash_cfg.get("demo_learning_rate", 1e-3)),
            ),
            verbose=1,
        )

        try:
            model.learn(
                total_timesteps=total_timesteps,
                callback=callback,
                progress_bar=True,
                reset_num_timesteps=False if resume_path else True,
            )
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        final_path = ckpt_dir / "final_model.zip"
        save_checkpoint(model, final_path)
        logger.info("Saved final model to %s", final_path)


if __name__ == "__main__":
    main()
