"""CLIP-conditioned decoder built on top of SDXL-style U-Net."""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn


class ConditioningAdapter(nn.Module):
    """Adapts Med-CLIP embeddings to the U-Net cross-attention conditioning."""

    def __init__(self, clip_dim: int, cross_attention_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(clip_dim, cross_attention_dim),
            nn.SiLU(),
            nn.Linear(cross_attention_dim, cross_attention_dim),
        )

    def forward(self, clip_embed: Tensor) -> Tensor:
        return self.proj(clip_embed)


class CLIPConditionedUNet(nn.Module):
    """Wrapper for SDXL U-Net that injects CLIP embeddings via cross-attention."""

    def __init__(self, unet: nn.Module, clip_dim: int, cross_attention_dim: int) -> None:
        super().__init__()
        self.unet = unet
        self.adapter = ConditioningAdapter(clip_dim, cross_attention_dim)

    def forward(
        self,
        latents: Tensor,
        timestep: Tensor,
        clip_embed: Tensor,
        text_embeddings: Optional[Tensor] = None,
    ) -> Tensor:
        conditioning = self.adapter(clip_embed)
        if text_embeddings is not None:
            conditioning = torch.cat([conditioning, text_embeddings], dim=1)
        return self.unet(latents, timestep, encoder_hidden_states=conditioning)


class CLIPConditionedDecoder(nn.Module):
    """Latent diffusion decoder that reconstructs medical images from CLIP embeddings."""

    def __init__(self, unet: nn.Module, vae: nn.Module, clip_dim: int, cross_attention_dim: int) -> None:
        super().__init__()
        self.unet = CLIPConditionedUNet(unet, clip_dim, cross_attention_dim)
        self.vae = vae

    def forward(
        self,
        latents: Tensor,
        timesteps: Tensor,
        clip_embed: Tensor,
        text_embeddings: Optional[Tensor] = None,
    ) -> Tensor:
        noise_pred = self.unet(latents, timesteps, clip_embed, text_embeddings)
        return noise_pred

    @torch.no_grad()
    def decode_latents(self, latents: Tensor) -> Tensor:
        images = self.vae.decode(latents / 0.18215)[0]
        images = (images.clamp(-1, 1) + 1) / 2
        return images

