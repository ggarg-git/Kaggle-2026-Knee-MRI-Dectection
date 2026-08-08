"""
Model definitions: vision encoder, text encoder, fusion head.

Kept as three separate pieces on purpose — you should be able to train
and validate the vision-only path first (simplest, fastest baseline),
then add text, then fuse. Debugging a single fused blob end-to-end from
day one is a common way to burn GPU hours on nothing.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.config import TARGET_COLUMNS

N_TARGETS = len(TARGET_COLUMNS)


class VisionEncoder(nn.Module):
    """
    Placeholder CNN encoder. Swap in a pretrained backbone (e.g. a
    ResNet/EfficientNet from Kaggle Models, attached as a dataset so it
    works with internet off) once the pipeline runs end-to-end.
    """

    def __init__(self, in_channels: int = 1, embed_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.proj = nn.Linear(32, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W)
        feat = self.net(x).flatten(1)
        return self.proj(feat)


class TextEncoder(nn.Module):
    """
    Placeholder text encoder. Swap in a pretrained transformer (e.g.
    ClinicalBERT/BioBERT) attached via Kaggle Models for internet-off
    compatibility. Until then, a stub so the fusion head has a defined
    interface to build against.
    """

    def __init__(self, vocab_size: int = 30522, embed_dim: int = 256):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # crude bag-of-embeddings stand-in — replace with a real transformer
        return self.embedding(input_ids)


class FusionModel(nn.Module):
    def __init__(self, embed_dim: int = 256, use_text: bool = False):
        super().__init__()
        self.use_text = use_text
        self.vision = VisionEncoder(embed_dim=embed_dim)
        self.text = TextEncoder(embed_dim=embed_dim) if use_text else None

        fused_dim = embed_dim * 2 if use_text else embed_dim
        self.head = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, N_TARGETS),
        )

    def forward(self, batch: dict) -> torch.Tensor:
        v = self.vision(batch["image"])
        if self.use_text:
            t = self.text(batch["input_ids"], batch["attention_mask"])
            fused = torch.cat([v, t], dim=1)
        else:
            fused = v
        return self.head(fused)  # raw logits, shape (B, 12)
