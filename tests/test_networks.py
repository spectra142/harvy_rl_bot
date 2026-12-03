import numpy as np
import torch

from agent.networks import HarvyFeatureExtractor
from env.observation import get_observation_space


def _features(model, obs):
    batch = {k: torch.as_tensor(v, dtype=torch.float32).unsqueeze(0) for k, v in obs.items()}
    with torch.no_grad():
        return model(batch)


def test_network_sees_scaled_inputs():
    torch.manual_seed(0)
    space = get_observation_space()
    space.seed(0)
    model = HarvyFeatureExtractor(space)
    obs = {k: np.asarray(v, dtype=np.float32) for k, v in space.sample().items()}
    obs["entity_healths"] = np.full_like(obs["entity_healths"], 20.0)  # the sampled bound is infinite
    obs["self_position"] = np.array([10.0, 64.0, 10.0], dtype=np.float32)
    obs["self_yaw"] = np.array([180.0], dtype=np.float32)
    base = _features(model, obs)

    # The same spot a million blocks away looks the same.
    far = dict(obs, self_position=np.array([1e6, 64.0, -1e6], dtype=np.float32))
    assert torch.allclose(base, _features(model, far))
    # Facing -180 and 180 is facing the same way.
    turned = dict(obs, self_yaw=np.array([-180.0], dtype=np.float32))
    assert torch.allclose(base, _features(model, turned), atol=1e-5)
    # Modern block state IDs (tens of thousands) are labels, not huge inputs.
    blocks = dict(obs, voxel_grid=np.full_like(obs["voxel_grid"], 26000.0))
    out = _features(model, blocks)
    assert torch.isfinite(out).all() and out.abs().max() < 10
