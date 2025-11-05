"""CLI for training the Diffusion Transformer with flow matching."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medclip_fm.config import FlowMatchingConfig
from medclip_fm.data.pipeline import MedicalImageDataset, collate_samples
from medclip_fm.models.diffusion_transformer import DiffusionTransformer
from medclip_fm.training.flow_matching_trainer import FlowMatchingTrainer
from medclip_fm.utils.text import tokenize_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Flow Matching Transformer")
    parser.add_argument("data_root", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FlowMatchingConfig()
    if args.batch_size is not None:
        config.batch_size = args.batch_size

    dataset = MedicalImageDataset(
        image_paths=list(args.data_root.glob("*")),
        reports=args.reports.read_text().splitlines(),
        tokenizer=lambda texts: tokenize_reports(texts, "bert-base-uncased", config.max_text_tokens),
    )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, collate_fn=lambda x: collate_samples(x))

    model = DiffusionTransformer(
        embed_dim=config.context_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        context_dim=config.context_dim + config.structured_context_dim,
        dropout=config.dropout,
        conditioning_dropout=config.conditioning_dropout,
    )

    def clip_embedding_fn(batch):
        raise NotImplementedError("Provide a function that returns Med-CLIP embeddings for the batch")

    trainer = FlowMatchingTrainer(model, config)
    trainer.fit(dataloader, clip_embedding_fn)


if __name__ == "__main__":
    main()

