"""PPO checkpoint persistence and learning from dashboard demonstrations."""

import logging
import os
from tempfile import NamedTemporaryFile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch as th
from stable_baselines3.common.callbacks import BaseCallback


def save_checkpoint(model, path):
    """Publish completed archives atomically."""
    with NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as file:
        temp = Path(file.name)
    try:
        model.save(str(temp))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class DemoLearner:
    """Behaviour cloning on actions a human demonstrated from the dashboard.

    PPO only learns from actions it sampled itself, so after each human session
    the policy is nudged toward what the human did with a few supervised passes
    that maximise log pi(human_action | obs). Each update covers the new session
    plus an equal random sample of older demonstrations, so earlier lessons are
    not forgotten.
    """

    def __init__(self, epochs: int = 10, batch_size: int = 64, max_demos: int = 20_000,
                 learning_rate: float = 1e-3, seed=None):
        if epochs < 1 or batch_size < 1 or max_demos < 1 or learning_rate <= 0:
            raise ValueError("demo_epochs, demo_batch_size, max_demos and demo_learning_rate must be positive")
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_demos = max_demos
        self.demos: List[Tuple[Dict[str, np.ndarray], int]] = []
        self.rng = np.random.default_rng(seed)

    def learn(self, model, new_demos) -> Dict[str, Any]:
        self.demos = (self.demos + list(new_demos))[-self.max_demos:]
        n_new = min(len(new_demos), len(self.demos))
        n_old = len(self.demos) - n_new
        idx = np.concatenate([
            np.arange(n_old, len(self.demos)),
            self.rng.choice(n_old, size=min(n_old, n_new), replace=False) if n_old else [],
        ]).astype(int)

        policy = model.policy
        # PPO's own rate is too gentle for a short session to show; PPO resets
        # the rate before its next update anyway, but restore it regardless.
        saved_lrs = [group["lr"] for group in policy.optimizer.param_groups]
        for group in policy.optimizer.param_groups:
            group["lr"] = self.learning_rate
        policy.set_training_mode(True)
        losses = []
        try:
            self._fit(model, idx, losses)
        finally:
            policy.set_training_mode(False)
            for group, lr in zip(policy.optimizer.param_groups, saved_lrs):
                group["lr"] = lr
        return {
            "demos": len(self.demos),
            "session": len(new_demos),
            "updates": len(losses),
            "loss": round(float(np.mean(losses)), 4),
        }

    def _fit(self, model, idx, losses) -> None:
        policy = model.policy
        for _ in range(self.epochs):
            self.rng.shuffle(idx)
            for start in range(0, len(idx), self.batch_size):
                batch = [self.demos[i] for i in idx[start:start + self.batch_size]]
                obs, _ = policy.obs_to_tensor({k: np.stack([o[k] for o, _ in batch]) for k in batch[0][0]})
                actions = th.as_tensor([a for _, a in batch], device=policy.device)
                _, log_prob, _ = policy.evaluate_actions(obs, actions)
                loss = -log_prob.mean()
                policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(policy.parameters(), model.max_grad_norm)
                policy.optimizer.step()
                losses.append(loss.item())


class HarvyTrainingCallback(BaseCallback):
    """Save PPO checkpoints and imitate human demonstrations as they arrive."""

    def __init__(
        self,
        checkpoint_dir: str,
        checkpoint_freq: int = 100_000,
        demo_learner: Optional[DemoLearner] = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if checkpoint_freq < 1:
            raise ValueError("checkpoint_freq must be positive")
        self.checkpoint_freq = checkpoint_freq
        self.demo_learner = demo_learner

    def _on_step(self) -> bool:
        if self.demo_learner is not None:
            for info in self.locals.get("infos", []):
                if info.get("demonstrations"):
                    stats = self.demo_learner.learn(self.model, info["demonstrations"])
                    self.training_env.env_method("note_learning", stats)
                    if self.verbose:
                        print(f"[callback] learned from {stats['session']} demonstrated actions: {stats}")

        if self.num_timesteps % self.checkpoint_freq < self.training_env.num_envs:
            path = self.checkpoint_dir / f"harvy_{self.num_timesteps}_steps.zip"
            save_checkpoint(self.model, path)
            if self.verbose:
                print(f"[callback] saved checkpoint {path}")

        return True


def find_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """Choose the newest intact checkpoint; never silently discard a failed run."""
    cp_dir = Path(checkpoint_dir)
    numbered = sorted(
        (p for p in cp_dir.glob("harvy_*_steps.zip")
         if p.name.removeprefix("harvy_").removesuffix("_steps.zip").isdecimal()),
        key=lambda p: int(p.name.removeprefix("harvy_").removesuffix("_steps.zip")),
        reverse=True,
    )
    final = cp_dir / "final_model.zip"
    candidates = list(numbered)
    if final.is_file():
        latest = numbered[0] if numbered else None
        position = 0 if latest is None or final.stat().st_mtime_ns >= latest.stat().st_mtime_ns else 1
        candidates.insert(position, final)

    for candidate in candidates:
        try:
            with zipfile.ZipFile(candidate) as archive:
                if {"data", "policy.pth"}.issubset(archive.namelist()) and archive.testzip() is None:
                    return str(candidate)
        except (OSError, zipfile.BadZipFile, RuntimeError):
            pass
        logging.getLogger(__name__).warning("Skipping invalid checkpoint archive %s", candidate)
    if candidates:
        raise ValueError(f"No intact checkpoint in {cp_dir}; specify a valid --resume path or use --resume none intentionally")
    return None
