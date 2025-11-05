"""Evaluation utilities for medical image generation."""
from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor


def cosine_similarity(a: Tensor, b: Tensor) -> Tensor:
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def _matrix_sqrt(m: Tensor) -> Tensor:
    if hasattr(torch.linalg, "sqrtm"):
        return torch.linalg.sqrtm(m)
    eigvals, eigvecs = torch.linalg.eigh(m)
    sqrt_eigvals = torch.clamp(eigvals, min=0).sqrt()
    return (eigvecs * sqrt_eigvals.unsqueeze(0)) @ eigvecs.T


def fid_score(real_features: Tensor, generated_features: Tensor) -> float:
    mu1 = real_features.mean(dim=0)
    mu2 = generated_features.mean(dim=0)
    sigma1 = torch.cov(real_features.t())
    sigma2 = torch.cov(generated_features.t())
    diff = mu1 - mu2
    covmean = _matrix_sqrt(sigma1 @ sigma2)
    fid = diff.dot(diff) + torch.trace(sigma1 + sigma2 - 2 * covmean)
    return float(fid)


def compute_metrics(real_embeddings: Tensor, generated_embeddings: Tensor) -> Dict[str, float]:
    sim = cosine_similarity(real_embeddings, generated_embeddings).mean().item()
    fid = fid_score(real_embeddings, generated_embeddings)
    return {"clip_similarity": sim, "fid": fid}

