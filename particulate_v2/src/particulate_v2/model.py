import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .data import JOINT_TYPES, PARTFIELD_DIM

GEOMETRY_WIDTH = 768
IMAGE_WIDTH = 256
TOKEN_WIDTH = GEOMETRY_WIDTH + IMAGE_WIDTH
MASK_WIDTH = 256


@dataclass(frozen=True)
class ModelConfig:
    image_dim: int
    layers: int = 6
    queries: int = 16
    heads: int = 16
    ffn_multiplier: int = 2


class VectorEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        frequencies = 1000.0 * torch.exp(-math.log(10000.0) * torch.arange(32) / 32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(195, GEOMETRY_WIDTH), nn.SiLU(), nn.Linear(GEOMETRY_WIDTH, GEOMETRY_WIDTH))

    def forward(self, vector):
        phase = vector.float().unsqueeze(-1) * self.frequencies
        encoding = torch.cat([phase.sin(), phase.cos()], dim=-1).flatten(-2)
        return self.mlp(torch.cat([encoding, vector], dim=-1))


class ArticulationBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.part_self = nn.MultiheadAttention(TOKEN_WIDTH, config.heads, batch_first=True)
        self.part_cross = nn.MultiheadAttention(TOKEN_WIDTH, config.heads, batch_first=True)
        self.point_cross = nn.MultiheadAttention(TOKEN_WIDTH, config.heads, batch_first=True)
        self.part_self_norm = nn.LayerNorm(TOKEN_WIDTH)
        self.part_cross_norm = nn.LayerNorm(TOKEN_WIDTH)
        self.point_cross_norm = nn.LayerNorm(TOKEN_WIDTH)
        self.point_keys_norm = nn.LayerNorm(TOKEN_WIDTH)
        self.part_keys_norm = nn.LayerNorm(TOKEN_WIDTH)
        self.part_ffn = self.feed_forward(config)
        self.point_ffn = self.feed_forward(config)

    @staticmethod
    def feed_forward(config):
        width = TOKEN_WIDTH * config.ffn_multiplier
        return nn.Sequential(nn.LayerNorm(TOKEN_WIDTH), nn.Linear(TOKEN_WIDTH, width), nn.GELU(), nn.Linear(width, TOKEN_WIDTH))

    def forward(self, points, parts):
        norm_parts = self.part_self_norm(parts)
        parts = parts + self.part_self(norm_parts, norm_parts, norm_parts, need_weights=False)[0]
        point_keys = self.point_keys_norm(points)
        parts = parts + self.part_cross(self.part_cross_norm(parts), point_keys, point_keys, need_weights=False)[0]
        part_keys = self.part_keys_norm(parts)
        points = points + self.point_cross(self.point_cross_norm(points), part_keys, part_keys, need_weights=False)[0]
        return points + self.point_ffn(points), parts + self.part_ffn(parts)


class ArticulationModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.partfield = nn.Linear(PARTFIELD_DIM, GEOMETRY_WIDTH)
        self.position = VectorEmbedding()
        self.normal = VectorEmbedding()
        self.appearance = nn.Linear(config.image_dim, IMAGE_WIDTH, bias=False)
        self.queries = nn.Parameter(torch.empty(config.queries, TOKEN_WIDTH))
        nn.init.normal_(self.queries, std=0.02)
        self.blocks = nn.ModuleList(ArticulationBlock(config) for _ in range(config.layers))
        self.point_norm = nn.LayerNorm(TOKEN_WIDTH)
        self.part_norm = nn.LayerNorm(TOKEN_WIDTH)

        self.part_point_mask = nn.Linear(TOKEN_WIDTH, MASK_WIDTH)
        self.part_query_mask = nn.Linear(TOKEN_WIDTH, MASK_WIDTH)
        self.part_present = nn.Linear(TOKEN_WIDTH, 1)
        self.child_key = nn.Linear(TOKEN_WIDTH, MASK_WIDTH)
        self.parent_key = nn.Linear(TOKEN_WIDTH, MASK_WIDTH)
        self.root_score = nn.Linear(TOKEN_WIDTH, 1)
        self.type_head = nn.Sequential(
            nn.Linear(2 * TOKEN_WIDTH, MASK_WIDTH), nn.GELU(), nn.Linear(MASK_WIDTH, len(JOINT_TYPES)),
        )
        self.joint_point_mask = nn.Linear(TOKEN_WIDTH, MASK_WIDTH)
        self.joint_query_mask = nn.Sequential(
            nn.Linear(2 * TOKEN_WIDTH, MASK_WIDTH), nn.GELU(), nn.Linear(MASK_WIDTH, MASK_WIDTH),
        )
        self.non_joint = nn.Linear(TOKEN_WIDTH, 1)

    def point_tokens(self, xyz, normals, partfield, image, visible):
        geometry = self.partfield(partfield) + self.position(xyz) + self.normal(normals)
        appearance = self.appearance(image).masked_fill(~visible.unsqueeze(-1), 0)
        return torch.cat([geometry, appearance], dim=-1)

    def forward(self, xyz, normals, partfield, image, visible):
        points = self.point_tokens(xyz, normals, partfield, image, visible)
        parts = self.queries.to(points.dtype).unsqueeze(0).expand(len(points), -1, -1)
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                points, parts = checkpoint(block, points, parts, use_reentrant=False)
            else:
                points, parts = block(points, parts)
        points = self.point_norm(points)
        parts = self.part_norm(parts)

        part_logits = self.part_point_mask(points) @ self.part_query_mask(parts).transpose(1, 2)
        children = self.child_key(parts)
        parents = self.parent_key(parts)
        parent_logits = (children @ parents.transpose(1, 2)) / math.sqrt(MASK_WIDTH)
        slots = parts.shape[1]
        diagonal = torch.eye(slots, dtype=torch.bool, device=parts.device)
        parent_logits = parent_logits.masked_fill(diagonal, -torch.inf)
        parent_logits = torch.cat([parent_logits, self.root_score(parts)], dim=-1)
        pairs = torch.cat([
            parts.unsqueeze(2).expand(-1, -1, slots, -1),
            parts.unsqueeze(1).expand(-1, slots, -1, -1),
        ], dim=-1)
        parent_context = parent_logits.softmax(dim=-1)[..., :slots] @ parts
        joint_queries = self.joint_query_mask(torch.cat([parts, parent_context], dim=-1))
        joint_logits = (self.joint_point_mask(points) @ joint_queries.transpose(1, 2)) / math.sqrt(MASK_WIDTH)
        return {
            "parts": part_logits / math.sqrt(MASK_WIDTH),
            "present": self.part_present(parts).squeeze(-1),
            "parents": parent_logits,
            "types": self.type_head(pairs),
            "joints": torch.cat([joint_logits, self.non_joint(points)], dim=-1),
        }
