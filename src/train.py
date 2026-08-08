"""
Training entrypoint. Runs on Kaggle Notebook A (internet ON, GPU on).

Usage inside a Kaggle notebook cell:
    import sys; sys.path.insert(0, "/kaggle/input/knee-mri-src")  # code mirror dataset
    !python -m src.train --config configs/baseline.yaml

Local usage (sanity-check the loop runs, CPU, tiny synthetic data):
    python -m src.train --config configs/baseline.yaml --smoke-test
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.config import load_config, TARGET_COLUMNS
from src.data import KneeMRIDataset, make_tiny_sample_df
from src.models import FusionModel


def macro_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Competition metric: macro-averaged AUC-ROC across the 12 targets."""
    scores = []
    for i in range(y_true.shape[1]):
        # a target column with only one class present can't compute AUC —
        # skip it for that batch/fold rather than crashing the whole run
        if len(np.unique(y_true[:, i])) < 2:
            continue
        scores.append(roc_auc_score(y_true[:, i], y_pred[:, i]))
    return float(np.mean(scores)) if scores else float("nan")


def run_epoch(model, loader, optimizer, criterion, device, train: bool):
    model.train() if train else model.eval()
    all_targets, all_preds = [], []
    total_loss = 0.0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            logits = model(batch)
            loss = criterion(logits, batch["targets"])

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * logits.size(0)
            all_targets.append(batch["targets"].detach().cpu().numpy())
            all_preds.append(torch.sigmoid(logits).detach().cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    return total_loss / len(loader.dataset), macro_auc(y_true, y_pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--smoke-test", action="store_true",
                         help="Run one tiny epoch on synthetic data to verify the loop works.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.smoke_test:
        train_df = make_tiny_sample_df(n=8)
        val_df = make_tiny_sample_df(n=4)
        # smoke test still needs *some* .npy files on disk to load from;
        # see notebooks/eda.ipynb for a snippet that writes random ones
        # to data/sample_cache/ before running this.
        cache_dir = "data/sample_cache"
    else:
        train_df = None  # TODO: load real train labels csv per cfg["train_labels_path"]
        val_df = None    # TODO: load real val split
        cache_dir = cfg["cache_dir"]

    train_ds = KneeMRIDataset(train_df, cache_dir, is_train=True)
    val_ds = KneeMRIDataset(val_df, cache_dir, is_train=True)

    train_loader = DataLoader(train_ds, batch_size=cfg.get("batch_size", 4), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.get("batch_size", 4), shuffle=False)

    model = FusionModel(use_text=cfg.get("use_text", False)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-4))
    criterion = torch.nn.BCEWithLogitsLoss()

    n_epochs = cfg.get("epochs", 1) if not args.smoke_test else 1
    for epoch in range(n_epochs):
        train_loss, train_auc = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        val_loss, val_auc = run_epoch(model, val_loader, optimizer, criterion, device, train=False)
        print(f"Epoch {epoch+1}/{n_epochs} | train_loss={train_loss:.4f} train_auc={train_auc:.4f} "
              f"| val_loss={val_loss:.4f} val_auc={val_auc:.4f}")

    out_path = cfg.get("checkpoint_path", "model.pth")
    torch.save(model.state_dict(), out_path)
    print(f"Saved weights to {out_path}")


if __name__ == "__main__":
    main()
