"""CLI for Med-CLIP pretraining."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import models

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medclip_fm.config import MedCLIPConfig
from medclip_fm.data.pipeline import MedicalImageDataset, collate_samples
from medclip_fm.models.medclip import MedCLIPModel
from medclip_fm.training.medclip_trainer import MedCLIPTrainer
from medclip_fm.utils.text import tokenize_reports

try:
    from transformers import AutoModel
except ImportError:  # pragma: no cover - optional dependency
    AutoModel = None  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Med-CLIP")
    parser.add_argument("data_root", type=Path, nargs="?", help="Directory containing DICOM/NIfTI files")
    parser.add_argument("reports", type=Path, nargs="?", help="Text file with line-aligned reports")
    parser.add_argument("--dataset", choices=["files", "medmnist"], default="files")
    parser.add_argument("--medmnist-subset", default="pathmnist", help="MedMNIST subset identifier, e.g. pathmnist")
    parser.add_argument("--medmnist-split", default="train", help="MedMNIST split to use (train/val/test)")
    parser.add_argument(
        "--medmnist-root", type=Path, default=Path("data/medmnist"), help="Cache directory for MedMNIST downloads"
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--image-resolution", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = MedCLIPConfig()
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.total_steps is not None:
        config.total_steps = args.total_steps
    if args.image_resolution is not None:
        config.image_resolution = args.image_resolution

    if args.dataset == "files":
        if args.data_root is None or args.reports is None:
            raise ValueError("data_root and reports must be provided when using the 'files' dataset")
        dataset = MedicalImageDataset(
            image_paths=list(args.data_root.glob("*")),
            reports=args.reports.read_text().splitlines(),
            tokenizer=lambda texts: tokenize_reports(texts, config.text_encoder_name, config.tokenizer_max_length),
        )
    else:
        from medclip_fm.data import create_medmnist_dataset

        if create_medmnist_dataset is None:  # type: ignore[truthy-bool]
            raise ImportError("Install the `medmnist` extra to use the built-in demo dataset.")
        dataset = create_medmnist_dataset(
            subset=args.medmnist_subset,
            split=args.medmnist_split,
            tokenizer=lambda texts: tokenize_reports(texts, config.text_encoder_name, config.tokenizer_max_length),
            image_size=config.image_resolution,
            root=args.medmnist_root,
        )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, collate_fn=lambda x: collate_samples(x))

    image_encoder = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    image_encoder.fc = torch.nn.Identity()
    if AutoModel is None:
        raise ImportError("transformers is required for Med-CLIP training")
    text_encoder = AutoModel.from_pretrained(config.text_encoder_name)
    model = MedCLIPModel(image_encoder=image_encoder, text_encoder=text_encoder, embed_dim=config.embedding_dim)

    trainer = MedCLIPTrainer(model, config)
    trainer.fit(dataloader)


if __name__ == "__main__":
    main()

