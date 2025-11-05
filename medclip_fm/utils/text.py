"""Text processing utilities for medical reports."""
from __future__ import annotations

from typing import Sequence, Tuple

import torch

try:
    from transformers import AutoTokenizer
except ImportError:  # pragma: no cover - optional dependency
    AutoTokenizer = None  # type: ignore

_TOKENIZER_CACHE = {}


def get_tokenizer(name: str):
    if AutoTokenizer is None:
        raise ImportError("transformers is required for tokenization")
    if name not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[name] = AutoTokenizer.from_pretrained(name)
    return _TOKENIZER_CACHE[name]


def tokenize_reports(reports: Sequence[str], tokenizer_name: str = "bert-base-uncased", max_length: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    tokenizer = get_tokenizer(tokenizer_name)
    encoded = tokenizer(
        list(reports),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return encoded["input_ids"], encoded["attention_mask"]

