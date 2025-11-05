"""Utility functions for loading DICOM series."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import torch

try:
    import pydicom
except ImportError:  # pragma: no cover - optional dependency
    pydicom = None


def _load_slice(path: Path) -> torch.Tensor:
    if pydicom is None:
        raise ImportError("pydicom is required to read DICOM files")
    dataset = pydicom.dcmread(str(path))
    pixel_array = dataset.pixel_array.astype("float32")
    image = torch.from_numpy(pixel_array)
    if image.ndim == 2:
        image = image.unsqueeze(0)
    return image


def load_dicom_series(path: Path) -> torch.Tensor:
    """Load either a single DICOM file or a directory containing a series."""

    path = Path(path)
    if path.is_dir():
        slices = sorted(path.glob("*.dcm"))
        if not slices:
            raise FileNotFoundError(f"No DICOM slices found in {path}")
        volume = torch.stack([_load_slice(slice_path) for slice_path in slices])
    else:
        volume = _load_slice(path)
    volume = volume.to(dtype=torch.float32)
    volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-6)
    return volume

