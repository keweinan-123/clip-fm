"""Diffusion Transformer trained with flow matching in Med-CLIP space."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class DiffusionTransformerOutput:
    velocity: Tensor
    mean: Tensor


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, timesteps: Tensor) -> Tensor:
        if timesteps.ndim > 1:
            timesteps = timesteps.squeeze(-1)
        half_dim = self.dim // 2
        device = timesteps.device
        positions = torch.arange(half_dim, device=device, dtype=torch.float32)
        inv_freq = torch.exp(-math.log(10000) * positions / max(half_dim - 1, 1))
        angles = timesteps[:, None] * inv_freq[None, :]
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        emb = F.gelu(self.linear1(emb))
        return self.linear2(emb)


class CrossAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int, context_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.context_proj = nn.Linear(context_dim, hidden_dim)

    def forward(self, x: Tensor, context: Optional[Tensor], attn_mask: Optional[Tensor] = None) -> Tensor:
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(x, x, x, need_weights=False)
        x = x + residual
        residual = x
        x = self.norm2(x)
        if context is not None:
            context = self.context_proj(context)
            x, _ = self.cross_attn(x, context, context, attn_mask=attn_mask, need_weights=False)
            x = x + residual
        x = x + self.ff(x)
        return x


class DiffusionTransformer(nn.Module):
    """Transformer that predicts velocities for flow matching in latent space."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        context_dim: int,
        dropout: float = 0.1,
        conditioning_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.token_proj = nn.Linear(embed_dim, hidden_dim)
        self.time_embed = TimeEmbedding(hidden_dim)
        self.layers = nn.ModuleList(
            [CrossAttentionBlock(hidden_dim, context_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.to_velocity = nn.Linear(hidden_dim, embed_dim)
        self.to_mean = nn.Linear(hidden_dim, embed_dim)
        self.conditioning_dropout = conditioning_dropout

    def forward(
        self,
        latents: Tensor,
        timesteps: Tensor,
        context: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        deterministic: bool = False,
    ) -> DiffusionTransformerOutput:
        batch, _, _ = latents.shape
        hidden = self.token_proj(latents)
        temb = self.time_embed(timesteps.view(batch))
        hidden = hidden + temb[:, None, :]
        if context is not None and self.training:
            dropout_mask = torch.rand(context.shape[0], device=context.device) < self.conditioning_dropout
            context = torch.where(dropout_mask[:, None, None], torch.zeros_like(context), context)
        for layer in self.layers:
            hidden = layer(hidden, context, attention_mask)
        hidden = self.out_norm(hidden)
        velocity = self.to_velocity(hidden)
        mean = self.to_mean(hidden)
        if deterministic:
            velocity = velocity.tanh()
        return DiffusionTransformerOutput(velocity=velocity, mean=mean)


def sample_schedule(timestep_schedule, num_samples: int, device: torch.device) -> Tensor:
    schedule = torch.tensor(timestep_schedule, device=device, dtype=torch.float32)
    if schedule.numel() == num_samples:
        return schedule
    return torch.linspace(0.0, 1.0, steps=num_samples, device=device)

