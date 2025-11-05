"""Data pipeline for medical imaging datasets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from ..utils.dicom import load_dicom_series
from ..utils.nifti import load_nifti_volume


@dataclass
class Sample:
    image: torch.Tensor
    report_tokens: torch.Tensor
    attention_mask: torch.Tensor
    metadata: Dict[str, str]
    structured_features: Optional[torch.Tensor] = None


class MedicalImageDataset(Dataset[Sample]):
    """Unified dataset that supports DICOM and NIfTI sources."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        reports: Sequence[str],
        tokenizer: Callable[[Sequence[str]], Tuple[torch.Tensor, torch.Tensor]],
        transforms: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        structured_features: Optional[Sequence[torch.Tensor]] = None,
    ) -> None:
        assert len(image_paths) == len(reports), "Images and reports must align"
        self.image_paths = list(image_paths)
        self.reports = list(reports)
        self.transforms = transforms
        self.structured_features = list(structured_features) if structured_features is not None else None
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_image(self, path: Path) -> torch.Tensor:
        ext = path.suffix.lower()
        if ext in {".dcm", ".dicom"}:
            image = load_dicom_series(path)
        elif ext in {".nii", ".nii.gz"}:
            image = load_nifti_volume(path)
        else:
            raise ValueError(f"Unsupported medical image format: {ext}")
        return image

    def __getitem__(self, index: int) -> Sample:
        image = self._load_image(self.image_paths[index])
        if self.transforms is not None:
            image = self.transforms(image)
        token_ids, attention_mask = self.tokenizer([self.reports[index]])
        sample = Sample(
            image=image,
            report_tokens=token_ids.squeeze(0),
            attention_mask=attention_mask.squeeze(0),
            metadata={"path": str(self.image_paths[index])},
            structured_features=None if self.structured_features is None else self.structured_features[index],
        )
        return sample


def collate_samples(samples: Sequence[Sample]) -> Sample:
    images = torch.stack([s.image for s in samples])
    tokens = torch.stack([s.report_tokens for s in samples])
    mask = torch.stack([s.attention_mask for s in samples])
    metadata = {"paths": [s.metadata["path"] for s in samples]}
    structured = None
    if samples[0].structured_features is not None:
        structured = torch.stack([s.structured_features for s in samples])  # type: ignore[arg-type]
    return Sample(image=images, report_tokens=tokens, attention_mask=mask, metadata=metadata, structured_features=structured)

