"""
PyTorch Dataset for the knee MRI + report multimodal data.

Reads from the CACHED tensors produced by preprocess.py, not raw
DICOM/NIfTI — keeps __getitem__ fast, which matters a lot when GPU hours
are rationed.

This class is written to work identically on:
  - local Mac (CPU, tiny sample dir, for debugging __getitem__ logic)
  - Kaggle training notebook (full cached data, GPU)
  - Kaggle submission notebook (test data, no labels, internet off)
so it takes plain paths/dataframes only — no environment-specific logic.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import TARGET_COLUMNS


class KneeMRIDataset(Dataset):
    def __init__(
        self,
        labels_df: pd.DataFrame,
        cache_dir: str | Path,
        tokenizer=None,
        max_text_len: int = 256,
        is_train: bool = True,
    ):
        """
        labels_df: must contain a study id column ('study_id' or similar)
                   and, if is_train, the 12 target columns from TARGET_COLUMNS.
                   For test-time (submission notebook), labels are absent.
        cache_dir: directory of .npy files produced by preprocess.py
        tokenizer: a HF tokenizer for the report text column, or None to
                   skip text (useful for an image-only baseline first)
        """
        self.df = labels_df.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        study_id = row["study_id"]

        volume = np.load(self.cache_dir / f"{study_id}.npy")
        image = torch.from_numpy(volume)

        item = {"study_id": study_id, "image": image}

        if self.tokenizer is not None and "report_text" in row:
            enc = self.tokenizer(
                str(row["report_text"]),
                truncation=True,
                max_length=self.max_text_len,
                padding="max_length",
                return_tensors="pt",
            )
            item["input_ids"] = enc["input_ids"].squeeze(0)
            item["attention_mask"] = enc["attention_mask"].squeeze(0)

        if self.is_train:
            targets = row[TARGET_COLUMNS].values.astype(np.float32)
            item["targets"] = torch.from_numpy(targets)

        return item


def make_tiny_sample_df(n: int = 8) -> pd.DataFrame:
    """
    Synthetic labels_df for smoke-testing the Dataset class locally
    without needing real competition data on hand yet.
    """
    data = {"study_id": [f"sample_{i:03d}" for i in range(n)]}
    for col in TARGET_COLUMNS:
        data[col] = np.random.randint(0, 2, size=n)
    return pd.DataFrame(data)
