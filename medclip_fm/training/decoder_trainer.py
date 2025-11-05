"""Training utilities for the CLIP-conditioned decoder."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import optim
from torch.cuda import amp
from torch.utils.data import DataLoader

from ..config import DecoderConfig
from ..data.pipeline import Sample
from ..models.decoder import CLIPConditionedDecoder
from ..utils.logging import setup_logging


@dataclass
class DecoderTrainingState:
    global_step: int = 0


class DecoderTrainer:
    def __init__(
        self,
        model: CLIPConditionedDecoder,
        config: DecoderConfig,
        optimizer: Optional[optim.Optimizer] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.optimizer = optimizer or optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        self.logger = setup_logging(name=self.__class__.__name__)
        self.state = DecoderTrainingState()
        self.scaler = amp.GradScaler()

    def _prepare_batch(self, batch: Sample, clip_embeddings: torch.Tensor, latents: torch.Tensor) -> tuple:
        return (
            clip_embeddings.to(self.device),
            latents.to(self.device),
            batch.report_tokens.to(self.device),
        )

    def fit(self, dataloader: DataLoader[Sample], clip_embedding_fn, noise_scheduler) -> None:
        self.model.train()
        for batch in dataloader:
            with torch.no_grad():
                clip_embeddings = clip_embedding_fn(batch)
            latents = torch.randn(batch.image.size(0), self.config.latent_channels, 64, 64)
            timesteps = noise_scheduler.sample_timesteps(latents.size(0))
            clip_embeddings, latents, report_tokens = self._prepare_batch(batch, clip_embeddings, latents)
            timesteps = timesteps.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with amp.autocast():
                noise_pred = self.model(latents, timesteps, clip_embeddings, report_tokens)
                noise_target = noise_scheduler.add_noise(latents, timesteps)
                loss = torch.mean((noise_pred - noise_target) ** 2)
            self.scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.state.global_step += 1
            if self.state.global_step % 50 == 0:
                self.logger.info("step=%d loss=%.4f", self.state.global_step, loss.item())

    @torch.no_grad()
    def infer(self, clip_embeddings: torch.Tensor, noise_scheduler, num_steps: int = 50) -> torch.Tensor:
        self.model.eval()
        latents = torch.randn(clip_embeddings.size(0), self.config.latent_channels, 64, 64, device=self.device)
        timesteps = noise_scheduler.get_inference_schedule(num_steps).to(self.device)
        for t in timesteps:
            noise_pred = self.model(latents, t.repeat(latents.size(0)), clip_embeddings.to(self.device))
            latents = noise_scheduler.step(noise_pred, t, latents)
        return self.model.decode_latents(latents)

