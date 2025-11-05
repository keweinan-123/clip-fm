"""Utilities for using MedMNIST as a lightweight training dataset."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

try:  # pragma: no cover - optional dependency for quickstarts
    import medmnist
    from medmnist import INFO
except ImportError as exc:  # pragma: no cover - handled at runtime
    raise ImportError(
        "medmnist is required for the built-in demo dataset. Install it with `pip install medmnist`."
    ) from exc

from .pipeline import Sample


def _default_label_text(labels: Sequence[str], indices: Sequence[int]) -> str:
    """Convert one-hot or multi-label indices into a textual description."""

    if not indices:
        return "no finding"
    return "; ".join(labels[i] for i in indices)


@dataclass
class MedMNISTDataset(Dataset[Sample]):
    """Adapter that turns MedMNIST samples into :class:`Sample` objects."""

    subset: str
    split: str
    tokenizer: Callable[[Sequence[str]], Tuple[torch.Tensor, torch.Tensor]]
    image_size: int = 224
    root: Path = Path("data/medmnist")
    download: bool = True
    labels_as_text: Optional[Callable[[Sequence[str], Sequence[int]], str]] = None

    def __post_init__(self) -> None:
        info = INFO[self.subset]
        data_class = getattr(medmnist, info["python_class"])
        self._dataset = data_class(split=self.split, download=self.download, root=str(self.root))
        label_mapping = info["label"]
        self._label_names = [label_mapping[str(i)] for i in range(len(label_mapping))]
        self._labels_to_text = self.labels_as_text or _default_label_text

    def __len__(self) -> int:  # pragma: no cover - simple proxy
        return len(self._dataset)

    def _prepare_image(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image)
        if tensor.ndim == 2:  # (H, W)
            tensor = tensor.unsqueeze(0)
        elif tensor.shape[0] != 3:  # (H, W, C) -> (C, H, W)
            tensor = tensor.permute(2, 0, 1)
        tensor = tensor.float() / 255.0
        if tensor.shape[0] == 1:  # repeat grayscale images to 3 channels for ResNet
            tensor = tensor.repeat(3, 1, 1)
        tensor = tensor.unsqueeze(0)
        tensor = F.interpolate(tensor, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return tensor.squeeze(0)

    def _labels_to_indices(self, raw_label: np.ndarray | int) -> Sequence[int]:
        if isinstance(raw_label, np.ndarray):
            if raw_label.ndim == 0:
                return [int(raw_label.item())]
            return [int(idx) for idx, value in enumerate(raw_label.tolist()) if value > 0]
        return [int(raw_label)]

    def __getitem__(self, index: int) -> Sample:
        image, label = self._dataset[index]
        indices = self._labels_to_indices(label)
        text = self._labels_to_text(self._label_names, indices)
        token_ids, attention_mask = self.tokenizer([text])
        sample = Sample(
            image=self._prepare_image(image),
            report_tokens=token_ids.squeeze(0),
            attention_mask=attention_mask.squeeze(0),
            metadata={"label_text": text, "indices": indices, "subset": self.subset},
            structured_features=None,
        )
        return sample


def create_medmnist_dataset(
    subset: str,
    split: str,
    tokenizer: Callable[[Sequence[str]], Tuple[torch.Tensor, torch.Tensor]],
    image_size: int = 224,
    root: Path | str = Path("data/medmnist"),
    download: bool = True,
    labels_as_text: Optional[Callable[[Sequence[str], Sequence[int]], str]] = None,
) -> MedMNISTDataset:
    """Factory helper used by the training scripts."""

    return MedMNISTDataset(
        subset=subset,
        split=split,
        tokenizer=tokenizer,
        image_size=image_size,
        root=Path(root),
        download=download,
        labels_as_text=labels_as_text,
    )


__all__ = ["MedMNISTDataset", "create_medmnist_dataset"]

