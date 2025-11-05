"""Data utilities exports."""
from .pipeline import MedicalImageDataset, Sample, collate_samples

__all__ = ["MedicalImageDataset", "Sample", "collate_samples"]

try:  # pragma: no cover - optional dependency
    from .medmnist import MedMNISTDataset, create_medmnist_dataset

    __all__ += ["MedMNISTDataset", "create_medmnist_dataset"]
except ImportError:  # pragma: no cover - medmnist not installed
    MedMNISTDataset = None  # type: ignore[assignment]
    create_medmnist_dataset = None  # type: ignore[assignment]

