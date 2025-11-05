"""Safety auditing utilities for generated medical images."""
from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor


class SafetyAuditor:
    def __init__(self, thresholds: Dict[str, float]) -> None:
        self.thresholds = thresholds

    def detect_artefacts(self, images: Tensor) -> Tensor:
        gradients = torch.abs(images[:, :, 1:, :] - images[:, :, :-1, :]).mean(dim=(-2, -1))
        threshold = self.thresholds.get("artefact", 0.2)
        return gradients > threshold

    def enforce(self, images: Tensor) -> Tensor:
        flags = self.detect_artefacts(images)
        mask = flags[:, None, None, None]
        clean_images = torch.where(mask, torch.zeros_like(images), images)
        return clean_images

    def audit(self, images: Tensor) -> Dict[str, float]:
        artefact_rate = self.detect_artefacts(images).float().mean().item()
        return {"artefact_rate": artefact_rate}

