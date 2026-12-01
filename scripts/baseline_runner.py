#!/usr/bin/env python3
"""Measure Harvy v2 before and after a short PPO run on private bot bridges."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import platform
import random
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor


class BaselineError(RuntimeError):
    """Raised when a run cannot produce valid measurements."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def private_addresses(host: str) -> list[str]:
    try:
        rows = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise BaselineError(f"Cannot resolve private bridge host {host!r}: {exc}") from exc
    addresses = sorted({row[4][0].split("%", 1)[0] for row in rows})
    if not addresses:
        raise BaselineError(f"Bridge host {host!r} resolved to no addresses")
    for value in addresses:
        address = ipaddress.ip_address(value)
        if not (address.is_private or address.is_loopback) or address.is_link_local:
            raise BaselineError(f"Refusing non-private bridge address {address}")
    return addresses


def validate_endpoints(train_host: str, train_port: int, eval_host: str, eval_port: int) -> dict:
    if not (1 <= train_port <= 65535 and 1 <= eval_port <= 65535):
        raise BaselineError("Ports must be in the range 1..65535")
    if train_port == eval_port:
        raise BaselineError("Training and evaluation require different bridge ports")
    return {
        "training": {"host": train_host, "port": train_port,
                     "addresses": private_addresses(train_host)},
        "evaluation": {"host": eval_host, "port": eval_port,
                       "addresses": private_addresses(eval_host)},
    }


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "stddev": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "stddev": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


class LearningTrace(BaseCallback):
    """Save reward, completed episodes, resource signals, overrides, and PPO losses."""

    LOSS_KEYS = (
        "train/value_loss", "train/policy_gradient_loss", "train/entropy_loss",
        "train/approx_kl", "train/clip_fraction",
    )

    def __init__(self, interval: int):
        super().__init__(verbose=0)
        self.interval = interval
        self.rows: list[dict[str, Any]] = []
        self.episode_returns: list[float] = []
        self.episode_lengths: list[float] = []
        self.window: dict[str, list[float]] = {}
        self.window_steps = 0
        self.window_overrides = 0
        self.non_finite_rewards = 0

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals.get("rewards", []), dtype=np.float64).reshape(-1)
        infos = self.locals.get("infos", [])
        self.window_steps += max(len(rewards), 1)
        for reward in rewards:
            if math.isfinite(float(reward)):
                self.window.setdefault("reward", []).append(float(reward))
            else:
                raise FloatingPointError("Non-finite training reward")
        for info in infos:
            self.window_overrides += int(bool(info.get("overridden", False)))
            signals = info.get("reward_signal", {}) or {}
            for key in ("alive_tick", "food_eaten", "item_mined", "hostiles_killed", "death"):
                parsed = number(signals.get(key))
                if parsed is not None:
                    self.window.setdefault(f"signal_{key}", []).append(parsed)
            episode = info.get("episode")
            if isinstance(episode, dict):
                ep_return, ep_length = number(episode.get("r")), number(episode.get("l"))
                if ep_return is not None:
                    self.episode_returns.append(ep_return)
                    self.window.setdefault("episode_return", []).append(ep_return)
                if ep_length is not None:
                    self.episode_lengths.append(ep_length)
                    self.window.setdefault("episode_length", []).append(ep_length)
        if self.n_calls % self.interval == 0:
            self._flush()
        return True

    def _flush(self) -> None:
        if not self.window_steps:
            return
        row: dict[str, Any] = {
            "timesteps": int(self.num_timesteps),
            "steps_in_window": self.window_steps,
            "action_overrides": self.window_overrides,
        }
        for key, values in self.window.items():
            if values:
                row[f"{key}_mean"] = float(statistics.fmean(values))
                if key in ("reward", "episode_return") and len(values) > 1:
                    row[f"{key}_std"] = float(statistics.pstdev(values))
        logger_values = getattr(getattr(self.model, "logger", None), "name_to_value", {})
        for key in self.LOSS_KEYS:
            value = number(logger_values.get(key))
            if value is not None:
                row[key] = value
        self.rows.append(row)
        self.window = {}
        self.window_steps = 0
        self.window_overrides = 0

    def _capture_update(self):
        values = self.model.logger.name_to_value
        losses = {key: float(values[key]) for key in self.LOSS_KEYS if key in values}
        if losses:
            if not all(math.isfinite(value) for value in losses.values()):
                raise FloatingPointError(f"Non-finite PPO update: {losses}")
            self.rows.append({"timesteps": self.num_timesteps, "ppo_update": losses})

    def _on_rollout_start(self):
        self._capture_update()

    def _on_training_end(self) -> None:
        self._flush()
        self._capture_update()


def make_env(repo: Path, config: dict[str, Any], host: str, port: int,
             goal_steps: int | None = None):
    sys.path.insert(0, str(repo / "src"))
    from env.minecraft_env import MinecraftEnv

    env_cfg = config.get("environment", {})
    raw = MinecraftEnv(
        host=host,
        port=port,
        max_episode_steps=max(int(env_cfg.get("max_episode_steps", 6000)), goal_steps or 0),
        tcp_timeout=float(env_cfg.get("tcp_timeout", 30.0)),
        reward_config=config.get("rewards", {}),
    )
    return raw, Monitor(raw)


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.benchmarks import TASKS, Progress


def verify_checkpoint(path: Path, live_model: PPO | None, device: str) -> tuple[PPO, dict]:
    if not path.is_file() or path.stat().st_size == 0:
        raise BaselineError(f"Checkpoint is missing or empty: {path}")
    loaded = PPO.load(str(path), device=device)
    return loaded, {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "reload_ok": True,
        "prediction_parity_checked": False,
        "prediction_parity": None,
        "_live_model": live_model,
    }


def evaluate(repo: Path, config: dict, checkpoint: Path, endpoint: dict,
             seed: int, episodes: int, task_names: list[str], device: str,
             live_model: PPO | None, *, max_steps: int | None = None,
             capture_steps: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    sys.path.insert(0, str(repo / "src"))
    model, integrity = verify_checkpoint(checkpoint, live_model, device)
    source_model = integrity.pop("_live_model")
    env_cfg = config.get("environment", {})
    max_env_steps = max(
        int(env_cfg.get("max_episode_steps", 6000)),
        max(TASKS[name]["max_steps"] for name in task_names),
    )
    raw_env = wrapped_env = None
    output: dict[str, list[dict[str, Any]]] = {name: [] for name in task_names}
    try:
        raw_env, wrapped_env = make_env(
            repo, config, endpoint["host"], endpoint["port"], max_env_steps
        )
        for task_index, name in enumerate(task_names):
            task = TASKS[name]
            for episode_index in range(episodes):
                episode_seed = (seed + 1000 + task_index * episodes + episode_index) % 2**32
                seed_all(episode_seed)
                obs, info = wrapped_env.reset(seed=episode_seed)
                if raw_env.sock is None:
                    raise BaselineError(
                        f"Evaluation bridge {endpoint['host']}:{endpoint['port']} did not connect"
                    )
                if not model.observation_space.contains(obs):
                    raise BaselineError("Observation space does not match checkpoint")
                if not integrity["prediction_parity_checked"] and source_model is not None:
                    current, _ = model.predict(obs, deterministic=True)
                    expected, _ = source_model.predict(obs, deterministic=True)
                    parity = int(np.asarray(current).reshape(-1)[0]) == int(
                        np.asarray(expected).reshape(-1)[0]
                    )
                    integrity["prediction_parity_checked"] = True
                    integrity["prediction_parity"] = parity
                    if not parity:
                        raise BaselineError("Reloaded checkpoint action differs from saved policy")

                start = time.monotonic()
                total_reward = 0.0
                overrides = 0
                min_health = float(info.get("health", 20.0))
                progress = Progress(name, raw_env, info, obs)
                signal_totals: dict[str, float] = {}
                steps = 0
                terminated = truncated = False
                cap = task["max_steps"] if max_steps is None else min(max_steps, task["max_steps"])
                evidence = []
                while not (terminated or truncated) and steps < cap:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = wrapped_env.step(action)
                    if info.get("connection_lost"):
                        raise BaselineError(
                            f"Evaluation bridge connection lost during {name} at step {steps + 1}"
                        )
                    steps += 1
                    if not math.isfinite(float(reward)):
                        raise BaselineError(f"Non-finite evaluation reward at step {steps}")
                    total_reward += float(reward)
                    min_health = min(min_health, float(info.get("health", 20.0)))
                    progress.update(obs, info, terminated)
                    overrides += int(bool(info.get("overridden", False)))
                    for key, value in (info.get("reward_signal", {}) or {}).items():
                        parsed = number(value)
                        if parsed is not None:
                            signal_totals[key] = signal_totals.get(key, 0.0) + parsed
                    if capture_steps:
                        evidence.append({
                            "step": steps, "policy_action": int(np.asarray(action).item()),
                            "reward": float(reward), "inventory_counts": info["inventory_counts"],
                            "reward_signal": info["reward_signal"],
                            "bridge_overridden": bool(info["overridden"]),
                            "skill_active": bool(info.get("skill_info")),
                        })
                    if progress.value >= task["target"]:
                        break
                success = progress.finish()
                survived = (
                    float(info.get("health", 0)) > 0
                    and info.get("termination_reason") != "death"
                    and not info.get("connection_lost", False)
                )
                output[name].append({
                    "seed": episode_seed,
                    "steps": steps,
                    "success": bool(success),
                    "survived": bool(survived),
                    "total_reward": total_reward,
                    "final_health": float(info.get("health", 0)),
                    "minimum_health": min_health,
                    "measured_value": progress.value,
                    "reward_signal_totals": signal_totals,
                    "action_overrides": overrides,
                    "termination_reason": info.get("termination_reason"),
                    "elapsed_seconds": time.monotonic() - start,
                    **({"step_evidence": evidence} if capture_steps else {}),
                })
    finally:
        if wrapped_env is not None:
            wrapped_env.close()
        elif raw_env is not None:
            raw_env.close()

    summaries = {}
    for name, rows in output.items():
        summaries[name] = {
            "episodes": rows,
            "success_rate": float(statistics.fmean(float(x["success"]) for x in rows)),
            "survival_rate": float(statistics.fmean(float(x["survived"]) for x in rows)),
            "steps": summary([float(x["steps"]) for x in rows]),
            "reward": summary([float(x["total_reward"]) for x in rows]),
            "measured_value": summary([float(x["measured_value"]) for x in rows]),
            "overrides": summary([float(x["action_overrides"]) for x in rows]),
        }
    return summaries, integrity


def git_info(repo: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Harvy v2 checkout")
    parser.add_argument("--config", type=Path, help="Defaults to <repo>/configs/default.yaml")
    parser.add_argument("--train-host", help="Private bridge host; defaults to YAML")
    parser.add_argument("--train-port", type=int, help="Training bridge port; defaults to YAML")
    parser.add_argument("--eval-host", help="Private evaluation bridge host; defaults to train host")
    parser.add_argument("--eval-port", type=int, help="Separate evaluation bridge port; defaults to train port + 1")
    parser.add_argument("--timesteps", type=int, default=4096)
    parser.add_argument("--ppo-n-steps", type=int)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seeds", default="17")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--log-every", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path.home() / "harvy-baselines" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo = args.repo.expanduser().resolve()
    if not (repo / "src/env/minecraft_env.py").is_file():
        raise BaselineError(f"Not a Harvy v2 checkout: {repo}")
    config_path = (args.config or repo / "configs/default.yaml").expanduser().resolve()
    if not config_path.is_file():
        raise BaselineError(f"Config not found: {config_path}")
    if args.timesteps < 2 or args.episodes < 1 or args.log_every < 1:
        raise BaselineError("timesteps must be >=2; episodes and log-every must be positive")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    env_cfg, train_cfg = config.get("environment", {}), config.get("training", {})
    train_host = args.train_host or env_cfg.get("host", "localhost")
    train_port = int(env_cfg.get("port", 9876)) if args.train_port is None else args.train_port
    eval_host = args.eval_host or train_host
    eval_port = train_port + 1 if args.eval_port is None else args.eval_port
    endpoints = validate_endpoints(train_host, train_port, eval_host, eval_port)
    task_names = [x.strip() for x in args.tasks.split(",") if x.strip()]
    if not task_names or any(x not in TASKS for x in task_names):
        raise BaselineError(f"Choose tasks from: {', '.join(TASKS)}")
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**32 for s in seeds):
        raise BaselineError("Use distinct nonnegative seeds below 2**32")
    if not seeds:
        raise BaselineError("At least one seed is required")

    n_steps = args.ppo_n_steps if args.ppo_n_steps is not None else min(int(train_cfg.get("n_steps", 2048)), args.timesteps)
    if n_steps < 2:
        raise BaselineError("PPO rollout length must be at least 2")
    batch_size = min(int(train_cfg.get("batch_size", 64)), n_steps)
    device = args.device
    if device == "auto":
        device = train_cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise BaselineError("CUDA selected but unavailable")

    output_dir = args.out.expanduser().resolve()
    if output_dir == repo or repo in output_dir.parents:
        raise BaselineError("Keep --out outside the checkout so the repository stays untouched")
    output_dir.mkdir(parents=True, exist_ok=False)
    reports = []

    sys.path.insert(0, str(repo / "src"))
    from agent.ppo_agent import create_ppo_agent

    for seed in seeds:
        seed_all(seed)
        run_dir = output_dir / f"seed-{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        train_raw = train_env = None
        train_raw, train_env = make_env(repo, config, train_host, train_port)
        live_model = None
        try:
            live_model = create_ppo_agent(
                env=train_env,
                network=config.get("network"),
                seed=seed,
                tensorboard_log=str(run_dir / "tensorboard"),
                device=device,
                learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=int(train_cfg.get("n_epochs", 4)),
                gamma=float(train_cfg.get("gamma", 0.99)),
                gae_lambda=float(train_cfg.get("gae_lambda", 0.95)),
                clip_range=float(train_cfg.get("clip_range", 0.2)),
                ent_coef=float(train_cfg.get("ent_coef", 0.01)),
                vf_coef=float(train_cfg.get("vf_coef", 0.5)),
                max_grad_norm=float(train_cfg.get("max_grad_norm", 0.5)),
                verbose=0,
            )
            initial_path = run_dir / "initial_policy.zip"
            live_model.save(str(initial_path))
        except Exception:
            train_env.close()
            raise

        try:
            initial_eval, initial_integrity = evaluate(
                repo, config, initial_path, {"host": eval_host, "port": eval_port},
                seed, args.episodes, task_names, device, live_model,
            )
            seed_all(seed)
            trace = LearningTrace(args.log_every)
            started = time.monotonic()
            live_model.learn(total_timesteps=args.timesteps, callback=trace)
            training_seconds = time.monotonic() - started
            final_path = run_dir / "trained_policy.zip"
            live_model.save(str(final_path))
        finally:
            train_env.close()

        final_eval, final_integrity = evaluate(
            repo, config, final_path, {"host": eval_host, "port": eval_port},
            seed, args.episodes, task_names, device, live_model,
        )
        reports.append({
            "seed": seed,
            "initial_checkpoint": initial_integrity,
            "initial_evaluation": initial_eval,
            "trained_checkpoint": final_integrity,
            "final_evaluation": final_eval,
            "training": {
                "requested_timesteps": args.timesteps,
                "actual_timesteps": int(live_model.num_timesteps),
                "seconds": training_seconds,
                "completed_episodes": len(trace.episode_returns),
                "episode_returns": trace.episode_returns,
                "episode_return_summary": summary(trace.episode_returns),
                "episode_lengths": trace.episode_lengths,
                "stability_trace": trace.rows,
                "non_finite_rewards": trace.non_finite_rewards,
            },
        })

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "repository_commit": git_info(repo, "rev-parse", "HEAD"),
        "repository_dirty": bool(git_info(repo, "status", "--porcelain")),
        "config_sha256": sha256(config_path),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "stable_baselines3": __import__("stable_baselines3").__version__,
        "gymnasium": __import__("gymnasium").__version__,
        "pyyaml": yaml.__version__,
        "device": device,
        "seeds": seeds,
        "timesteps_per_seed_requested": args.timesteps,
        "ppo_n_steps": n_steps,
        "ppo_batch_size": batch_size,
        "episodes_per_task_phase": args.episodes,
        "tasks": task_names,
        "endpoints": endpoints,
        "command": sys.argv,
        "runs": reports,
        "reproducibility_note": (
            "Python seeds do not reset Minecraft world state or server randomness. "
            "Use a private, resettable evaluation world for comparable reruns."
        ),
    }
    json_path = output_dir / "baseline_report.json"
    md_path = output_dir / "baseline_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = ["# Harvy v2 baseline report", "", f"Created: {report['created_utc']}",
          f"Repository commit: `{report['repository_commit'] or 'unknown'}`",
          f"Configuration SHA-256: `{report['config_sha256']}`", "",
          "The runner evaluates the initial policy, trains PPO, then evaluates the saved policy. "
          "Training and evaluation use separate private bridge ports. The evaluation connection "
          "is reused across episode resets.", ""]
    for run in reports:
        md.extend([f"## Seed {run['seed']}", "",
                   f"Training timesteps: {run['training']['actual_timesteps']} "
                   f"(requested {run['training']['requested_timesteps']})",
                   f"Episode-return mean: {run['training']['episode_return_summary']['mean']}",
                   f"Trained checkpoint SHA-256: `{run['trained_checkpoint']['sha256']}`", "",
                   "| Phase | Task | Success | Survival | Mean steps | Mean reward | Mean measured value | Mean overrides |",
                   "|---|---|---:|---:|---:|---:|---:|---:|"])
        for phase in ("initial_evaluation", "final_evaluation"):
            for task_name, item in run[phase].items():
                md.append(f"| {phase.replace('_', ' ')} | {task_name} | {item['success_rate']} | "
                          f"{item['survival_rate']} | {item['steps']['mean']} | "
                          f"{item['reward']['mean']} | {item['measured_value']['mean']} | "
                          f"{item['overrides']['mean']} |")
        md.extend(["", "PPO/reward trace:", "", "```json",
                   json.dumps(run["training"]["stability_trace"], indent=2), "```", ""])
        md.append(f"Initial checkpoint reload/parity: `{run['initial_checkpoint']['reload_ok']}` / "
                  f"`{run['initial_checkpoint']['prediction_parity']}`")
        md.append(f"Trained checkpoint reload/parity: `{run['trained_checkpoint']['reload_ok']}` / "
                  f"`{run['trained_checkpoint']['prediction_parity']}`")
        md.append("")
    md.extend(["## Reproducibility", "", report["reproducibility_note"], ""])
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaselineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
