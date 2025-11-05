"""Med-CLIP model definition."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ProjectionHead(nn.Module):
    """Projection head that maps encoder features to the shared embedding space."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.linear1(x)
        hidden = F.gelu(hidden)
        hidden = self.dropout(hidden)
        hidden = self.linear2(hidden)
        hidden = self.layer_norm(hidden)
        return hidden


class MedCLIPModel(nn.Module):
    """Contrastive image-text representation model for medical imaging."""

    def __init__(
        self,
        image_encoder: nn.Module,
        text_encoder: nn.Module,
        embed_dim: int,
        logit_scale_init: float = math.log(1 / 0.07),
        projection_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.image_proj = ProjectionHead(self._get_out_dim(image_encoder), embed_dim, projection_dropout)
        self.text_proj = ProjectionHead(self._get_out_dim(text_encoder), embed_dim, projection_dropout)
        self.logit_scale = nn.Parameter(torch.tensor(logit_scale_init))

    @staticmethod
    def _get_out_dim(module: nn.Module) -> int:
        if hasattr(module, "embed_dim"):
            return int(getattr(module, "embed_dim"))
        if hasattr(module, "config") and hasattr(module.config, "hidden_size"):
            return int(module.config.hidden_size)  # type: ignore[union-attr]
        if hasattr(module, "hidden_size"):
            return int(getattr(module, "hidden_size"))
        raise ValueError("Cannot infer encoder output dimension; please supply a module with metadata.")

    def encode_image(self, image: Tensor) -> Tensor:
        features = self.image_encoder(image)
        if isinstance(features, tuple):
            features = features[0]
        if features.ndim > 2:
            features = features.mean(dim=(-2, -1))
        return self.image_proj(features)

    def encode_text(self, text: Tensor, attention_mask: Optional[Tensor] = None) -> Tensor:
        encoder_outputs = self.text_encoder(input_ids=text, attention_mask=attention_mask)
        if isinstance(encoder_outputs, dict):
            token_embeddings = encoder_outputs["last_hidden_state"]
        else:
            token_embeddings = encoder_outputs[0]
        cls_embedding = token_embeddings[:, 0]
        return self.text_proj(cls_embedding)

    def forward(
        self,
        image: Tensor,
        text: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        image_embed = F.normalize(self.encode_image(image), dim=-1)
        text_embed = F.normalize(self.encode_text(text, attention_mask), dim=-1)
        logit_scale = self.logit_scale.exp().clamp(max=100)
        logits_per_image = logit_scale * image_embed @ text_embed.t()
        logits_per_text = logits_per_image.t()
        return {
            "image_embed": image_embed,
            "text_embed": text_embed,
            "logits_per_image": logits_per_image,
            "logits_per_text": logits_per_text,
        }

    @torch.no_grad()
    def compute_similarity(
        self,
        image_embed: Tensor,
        text_embed: Tensor,
    ) -> Tensor:
        image_embed = F.normalize(image_embed, dim=-1)
        text_embed = F.normalize(text_embed, dim=-1)
        logit_scale = self.logit_scale.exp().clamp(max=100)
        return logit_scale * image_embed @ text_embed.t()


def contrastive_loss(logits: Tensor) -> Tensor:
    """Symmetric cross-entropy loss over image-text pairs."""

    labels = torch.arange(logits.size(0), device=logits.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_i + loss_t)


def medclip_loss(outputs: Dict[str, Tensor]) -> Tensor:
    return contrastive_loss(outputs["logits_per_image"])

