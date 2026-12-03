"""Custom feature extractor for Harvy v2.

SB3 only supports Dict observation spaces composed of Box spaces, so categorical
features (held item, entity types, block IDs) are stored as floats and cast to
long inside the embedding layers.

Observations stay raw because the skills read them; scaling happens here so
every input the network sees is roughly in [-1, 1].
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces

from env.observation import ITEM_TO_ID, MAX_ENTITIES, ENTITY_VOCAB_SIZE


class SelfEncoder(nn.Module):
    """Encode self-state: health/food/height/yaw/pitch + held item embedding.

    World X/Z are left out: they are huge, and the same cave or tree means the
    same thing anywhere in the world. Height still matters (caves, ore levels).
    """

    def __init__(self, embedding_dim: int = 64):
        super().__init__()
        self.item_embedding = nn.Embedding(len(ITEM_TO_ID), 16)
        # item_emb(16) + health, food, armor, height, sin/cos yaw, pitch (7) = 23
        self.mlp = nn.Sequential(
            nn.Linear(23, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict) -> torch.Tensor:
        item_ids = observations["self_held_item_id"].squeeze(-1).long()
        item_emb = self.item_embedding(item_ids)
        yaw = torch.deg2rad(observations["self_yaw"])  # sin/cos: -180 and 180 face the same way
        stats = torch.cat(
            [
                observations["self_health"] / 20.0,
                observations["self_food"] / 20.0,
                observations["self_armor"] / 20.0,
                observations["self_position"][..., 1:2] / 320.0,
                torch.sin(yaw),
                torch.cos(yaw),
                observations["self_pitch"] / 90.0,
            ],
            dim=-1,
        )
        x = torch.cat([item_emb, stats], dim=-1)
        return self.mlp(x)


class InventoryEncoder(nn.Module):
    """Encode inventory counts."""

    def __init__(self, embedding_dim: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(len(ITEM_TO_ID), 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict) -> torch.Tensor:
        # log1p: owning 1 vs 0 of something matters more than 60 vs 64.
        return self.mlp(torch.log1p(observations["inventory"]))


class EntityEncoder(nn.Module):
    """Encode nearby entities with sum pooling."""

    def __init__(self, embedding_dim: int = 64, max_entities: int = MAX_ENTITIES):
        super().__init__()
        self.type_embedding = nn.Embedding(ENTITY_VOCAB_SIZE, 16)
        # type_emb(16) + distance(1) + health(1) + hostile(1) + position(3) = 22
        self.mlp = nn.Sequential(
            nn.Linear(22, 32),
            nn.ReLU(),
            nn.Linear(32, embedding_dim),
            nn.ReLU(),
        )
        self.max_entities = max_entities

    def forward(self, observations: dict) -> torch.Tensor:
        type_ids = observations["entity_type_ids"].long()
        type_emb = self.type_embedding(type_ids)  # [B, N, 16]
        features = torch.cat(
            [
                type_emb,
                observations["entity_distances"] / 32.0,  # the bot reports entities within 32 blocks
                observations["entity_healths"] / 20.0,
                observations["entity_hostiles"],
                observations["entity_positions"] / 32.0,
            ],
            dim=-1,
        )
        emb = self.mlp(features)  # [B, N, D]
        return emb.sum(dim=1)  # [B, D]


class VoxelEncoder(nn.Module):
    """3D CNN over the voxel grid.

    Voxels are block state IDs, which are labels, not amounts: stone is not
    "less than" diamond ore. Each state gets its own learned vector instead.
    """

    VOCAB = 65536  # every uint16 state ID the bot can send
    CHANNELS = 8

    def __init__(self, embedding_dim: int = 64):
        super().__init__()
        self.block_embedding = nn.Embedding(self.VOCAB, self.CHANNELS)
        self.conv = nn.Sequential(
            nn.Conv3d(self.CHANNELS, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv3d(64, embedding_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        # 11x11x7 -> after stride2 -> 6x6x4 -> after stride2 -> 3x3x2
        self.fc = nn.Linear(embedding_dim * 3 * 3 * 2, embedding_dim)

    def forward(self, observations: dict) -> torch.Tensor:
        ids = observations["voxel_grid"].long().clamp(0, self.VOCAB - 1)
        x = self.block_embedding(ids).permute(0, 4, 1, 2, 3)  # [B, X, Z, Y, C] -> [B, C, X, Z, Y]
        x = self.conv(x)
        x = x.reshape(x.size(0), -1)
        return F.relu(self.fc(x))


class EnvEncoder(nn.Module):
    """Encode environmental features."""

    def __init__(self, embedding_dim: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict) -> torch.Tensor:
        day = observations["env_time_of_day"] * (2 * math.pi / 24000.0)  # a cycle: 23999 is next to 0
        features = torch.cat(
            [
                torch.sin(day),
                torch.cos(day),
                observations["env_can_see_sky"],
                observations["env_in_water"],
                observations["env_on_ground"],
                observations["env_danger_level"],
            ],
            dim=-1,
        )
        return self.mlp(features)


class HarvyFeatureExtractor(BaseFeaturesExtractor):
    """Combined feature extractor for all observation modalities."""

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)

        self.self_encoder = SelfEncoder(64)
        self.inventory_encoder = InventoryEncoder(32)
        self.entity_encoder = EntityEncoder(64)
        self.voxel_encoder = VoxelEncoder(64)
        self.env_encoder = EnvEncoder(32)

        total_dim = 64 + 32 + 64 + 64 + 32  # = 256
        self.projection = nn.Sequential(
            nn.Linear(total_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict) -> torch.Tensor:
        self_emb = self.self_encoder(observations)
        inv_emb = self.inventory_encoder(observations)
        entity_emb = self.entity_encoder(observations)
        voxel_emb = self.voxel_encoder(observations)
        env_emb = self.env_encoder(observations)

        combined = torch.cat(
            [self_emb, inv_emb, entity_emb, voxel_emb, env_emb],
            dim=-1,
        )
        return self.projection(combined)
