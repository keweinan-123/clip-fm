"""Flow Matching trainer for Diffusion Transformer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import optim
from torch.cuda import amp
from torch.utils.data import DataLoader

from ..config import FlowMatchingConfig
from ..data.pipeline import Sample
from ..models.diffusion_transformer import DiffusionTransformer, sample_schedule
from ..utils.logging import setup_logging


@dataclass
class FlowMatchingState:
    global_step: int = 0


class FlowMatchingTrainer:
    def __init__(
        self,
        model: DiffusionTransformer,
        config: FlowMatchingConfig,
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
        self.state = FlowMatchingState()
        self.scaler = amp.GradScaler()

    def _prepare_batch(self, batch: Sample) -> Sample:
        return Sample(
            image=batch.image.to(self.device, non_blocking=True),
            report_tokens=batch.report_tokens.to(self.device, non_blocking=True),
            attention_mask=batch.attention_mask.to(self.device, non_blocking=True),
            metadata=batch.metadata,
            structured_features=None if batch.structured_features is None else batch.structured_features.to(self.device),
        )

    def step(self, batch: Sample, clip_embeddings: torch.Tensor) -> torch.Tensor:
        batch = self._prepare_batch(batch)
        clip_embeddings = clip_embeddings.to(self.device)
        latents = torch.randn_like(clip_embeddings)
        t = torch.rand(latents.size(0), device=self.device)
        schedule = sample_schedule(self.config.timestep_schedule, latents.size(0), self.device)
        t = t * schedule.max()
        interpolated = (1 - t)[:, None] * clip_embeddings + t[:, None] * latents
        velocity_target = latents - clip_embeddings
        context = batch.report_tokens.float()
        if batch.structured_features is not None:
            context = torch.cat([context, batch.structured_features], dim=-1)
        outputs = self.model(
            latents=interpolated.unsqueeze(1),
            timesteps=t[:, None],
            context=context.unsqueeze(1),
            attention_mask=batch.attention_mask.unsqueeze(1),
        )
        pred_velocity = outputs.velocity.squeeze(1)
        loss = torch.mean((pred_velocity - velocity_target) ** 2)
        return loss

    def fit(self, dataloader: DataLoader[Sample], clip_embedding_fn) -> None:
        self.model.train()
        for batch in dataloader:
            with torch.no_grad():
                clip_embeddings = clip_embedding_fn(batch)
            self.optimizer.zero_grad(set_to_none=True)
            with amp.autocast():
                loss = self.step(batch, clip_embeddings)
            self.scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.state.global_step += 1
            if self.state.global_step % 100 == 0:
                self.logger.info("step=%d loss=%.4f", self.state.global_step, loss.item())

