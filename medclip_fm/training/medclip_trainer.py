"""Med-CLIP pretraining utilities."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import optim
from torch.cuda import amp
from torch.utils.data import DataLoader

from ..config import MedCLIPConfig
from ..data.pipeline import Sample
from ..models.medclip import MedCLIPModel, medclip_loss
from ..utils.logging import setup_logging


@dataclass
class MedCLIPTrainingState:
    global_step: int = 0
    best_loss: float = float("inf")


class MedCLIPTrainer:
    def __init__(
        self,
        model: MedCLIPModel,
        config: MedCLIPConfig,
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
        self.state = MedCLIPTrainingState()
        self.scaler = amp.GradScaler(enabled=config.use_mixed_precision)

    def _prepare_batch(self, batch: Sample) -> Sample:
        return Sample(
            image=batch.image.to(self.device, non_blocking=True),
            report_tokens=batch.report_tokens.to(self.device, non_blocking=True),
            attention_mask=batch.attention_mask.to(self.device, non_blocking=True),
            metadata=batch.metadata,
            structured_features=batch.structured_features,
        )

    def fit(self, dataloader: DataLoader[Sample]) -> None:
        self.model.train()
        for batch in dataloader:
            batch = self._prepare_batch(batch)
            self.optimizer.zero_grad(set_to_none=True)
            with amp.autocast(enabled=self.config.use_mixed_precision):
                outputs = self.model(batch.image, batch.report_tokens, batch.attention_mask)
                loss = medclip_loss(outputs)
            self.scaler.scale(loss).backward()
            if self.config.gradient_checkpointing:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            self.state.global_step += 1
            if self.state.global_step % 100 == 0:
                self.logger.info("step=%d loss=%.4f", self.state.global_step, loss.item())

            if self.state.global_step >= self.config.total_steps:
                break

    def evaluate(self, dataloader: DataLoader[Sample]) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        with torch.no_grad():
            for batch in dataloader:
                batch = self._prepare_batch(batch)
                outputs = self.model(batch.image, batch.report_tokens, batch.attention_mask)
                loss = medclip_loss(outputs)
                total_loss += loss.item()
                num_batches += 1
        self.model.train()
        return total_loss / max(1, num_batches)

