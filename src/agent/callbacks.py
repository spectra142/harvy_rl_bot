"""Periodic and final PPO checkpoint persistence."""

import os
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Optional

from stable_baselines3.common.callbacks import BaseCallback


def save_checkpoint(model, path):
    """Publish completed archives atomically so readers can snapshot a running job."""
    with NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as file:
        temp = Path(file.name)
    try:
        model.save(str(temp))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class HarvyTrainingCallback(BaseCallback):
    """Save PPO checkpoints using the cumulative training step count."""

    def __init__(
        self,
        checkpoint_dir: str,
        checkpoint_freq: int = 100_000,
        knowledge_base=None,
        replay_buffer=None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if checkpoint_freq < 1:
            raise ValueError("checkpoint_freq must be positive")
        self.checkpoint_freq = checkpoint_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self.checkpoint_freq < self.training_env.num_envs:
            path = self.checkpoint_dir / f"harvy_{self.num_timesteps}_steps.zip"
            save_checkpoint(self.model, path)
            if self.verbose:
                print(f"[callback] saved checkpoint {path}")

        return True

    def _on_training_end(self) -> None:
        final_path = self.checkpoint_dir / "final_model.zip"
        save_checkpoint(self.model, final_path)


def find_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """Return path to the most recent checkpoint by step count."""
    cp_dir = Path(checkpoint_dir)
    if not cp_dir.exists():
        return None
    numbered = [(int(p.stem.split("_")[1]), p) for p in cp_dir.glob("harvy_*_steps.zip")
                if p.stem.split("_")[1].isdigit()]
    latest = max(numbered)[1] if numbered else None
    final = cp_dir / "final_model.zip"
    if final.exists() and (latest is None or final.stat().st_mtime_ns >= latest.stat().st_mtime_ns):
        return str(final)
    return str(latest) if latest else None
