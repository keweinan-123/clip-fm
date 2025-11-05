"""CLI for training the CLIP-conditioned decoder."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medclip_fm.config import DecoderConfig
from medclip_fm.data.pipeline import MedicalImageDataset, collate_samples
from medclip_fm.training.decoder_trainer import DecoderTrainer
from medclip_fm.utils.text import tokenize_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CLIP-conditioned decoder")
    parser.add_argument("data_root", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DecoderConfig()
    if args.batch_size is not None:
        config.batch_size = args.batch_size

    dataset = MedicalImageDataset(
        image_paths=list(args.data_root.glob("*")),
        reports=args.reports.read_text().splitlines(),
        tokenizer=lambda texts: tokenize_reports(texts, "bert-base-uncased", 128),
    )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, collate_fn=lambda x: collate_samples(x))

    def build_decoder():
        raise NotImplementedError("Instantiate SDXL U-Net and VAE and wrap with CLIPConditionedDecoder")

    def clip_embedding_fn(batch):
        raise NotImplementedError("Return Med-CLIP embeddings for the batch")

    class DummyScheduler:
        def __init__(self, num_train_timesteps: int) -> None:
            self.num_train_timesteps = num_train_timesteps

        def sample_timesteps(self, batch_size: int):
            return torch.randint(0, self.num_train_timesteps, (batch_size,))

        def add_noise(self, latents, timesteps):
            noise = torch.randn_like(latents)
            return latents + noise

        def get_inference_schedule(self, num_steps: int):
            return torch.linspace(self.num_train_timesteps - 1, 0, num_steps)

        def step(self, noise_pred, t, latents):
            return latents - noise_pred

    decoder = build_decoder()
    trainer = DecoderTrainer(decoder, config)
    trainer.fit(dataloader, clip_embedding_fn, DummyScheduler(config.num_train_timesteps))


if __name__ == "__main__":
    main()

