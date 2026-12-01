"""Periodic and final PPO checkpoint persistence."""

import os
from tempfile import NamedTemporaryFile
import logging
import zipfile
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
