"""Configuration dataclasses for Med-CLIP + Flow-Matching training."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence


def _default_schedule() -> Sequence[float]:
    return [0.0, 0.25, 0.5, 0.75, 1.0]


@dataclass
class MedCLIPConfig:
    """Hyper-parameters for Med-CLIP pretraining."""

    image_encoder_name: str = "resnet50"
    text_encoder_name: str = "bert-base-uncased"
    embedding_dim: int = 1024
    temperature: float = 0.07
    image_resolution: int = 512
    augmentations: Sequence[str] = field(
        default_factory=lambda: [
            "RandomResizedCrop",
            "RandomHorizontalFlip",
            "ColorJitter",
        ]
    )
    tokenizer_max_length: int = 128
    projection_dropout: float = 0.1
    use_mixed_precision: bool = True
    gradient_checkpointing: bool = True
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    batch_size: int = 64
    warmup_steps: int = 2000
    total_steps: int = 200000


@dataclass
class FlowMatchingConfig:
    """Hyper-parameters for flow-matching Diffusion Transformer."""

    hidden_dim: int = 1024
    num_heads: int = 16
    num_layers: int = 24
    mlp_ratio: float = 4.0
    context_dim: int = 1024
    timestep_schedule: Sequence[float] = field(default_factory=_default_schedule)
    noise_schedule: str = "cosine"
    max_text_tokens: int = 128
    structured_context_dim: int = 256
    dropout: float = 0.1
    conditioning_dropout: float = 0.05
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    ema_decay: float = 0.999
    batch_size: int = 32
    gradient_clip_norm: float = 1.0


@dataclass
class DecoderConfig:
    """Configuration for CLIP-conditioned SDXL decoder."""

    unet_type: str = "sdxl-base"
    guidance_scale: float = 5.0
    latent_channels: int = 4
    clip_embedding_dim: int = 1024
    finetune_layers: Optional[List[str]] = None
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    batch_size: int = 4
    num_train_timesteps: int = 1000
    scheduler_type: str = "ddim"

