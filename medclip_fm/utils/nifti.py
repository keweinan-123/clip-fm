"""NIfTI volume loading utilities."""
from __future__ import annotations

from pathlib import Path

import torch

try:
    import nibabel as nib
except ImportError:  # pragma: no cover - optional dependency
    nib = None


def load_nifti_volume(path: Path) -> torch.Tensor:
    if nib is None:
        raise ImportError("nibabel is required to read NIfTI files")
    img = nib.load(str(path))
    data = img.get_fdata(dtype="float32")
    volume = torch.from_numpy(data)
    if volume.ndim == 3:
        volume = volume.unsqueeze(0)
    volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-6)
    return volume

