"""CLI for Med-CLIP pretraining."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import models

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
    parser.add_argument("data_root", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = MedCLIPConfig()
    if args.batch_size is not None:
        config.batch_size = args.batch_size

    dataset = MedicalImageDataset(
        image_paths=list(args.data_root.glob("*")),
        reports=args.reports.read_text().splitlines(),
        tokenizer=lambda texts: tokenize_reports(texts, config.text_encoder_name, config.tokenizer_max_length),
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

