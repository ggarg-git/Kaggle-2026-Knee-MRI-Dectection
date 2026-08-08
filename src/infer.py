"""
Inference entrypoint. Runs on Kaggle Notebook B (internet OFF — this is
the one you hit Submit on). Keep this file minimal and fast: it has to
run well within the 9-hour cap, and it cannot download anything.

All inputs (code mirror, trained weights, competition test data) must
already be attached to the notebook as Kaggle Dataset/Model resources
before this runs.

Usage inside the submission notebook:
    import sys; sys.path.insert(0, "/kaggle/input/knee-mri-src")
    !python -m src.infer \
        --config configs/baseline.yaml \
        --weights /kaggle/input/knee-mri-weights/model.pth \
        --test-labels /kaggle/input/<comp>/test.csv \
        --cache-dir /kaggle/input/<comp>/test \
        --output /kaggle/working/submission.csv
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import load_config, TARGET_COLUMNS
from src.data import KneeMRIDataset
from src.models import FusionModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--test-labels", type=str, required=True,
                         help="CSV with study ids (and report_text if using text) for the test set.")
    parser.add_argument("--cache-dir", type=str, required=True)
    parser.add_argument("--output", type=str, default="submission.csv")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_df = pd.read_csv(args.test_labels)
    test_ds = KneeMRIDataset(test_df, args.cache_dir, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.get("batch_size", 8), shuffle=False)

    model = FusionModel(use_text=cfg.get("use_text", False)).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    study_ids, all_preds = [], []
    with torch.no_grad():
        for batch in test_loader:
            ids = batch.pop("study_id")
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            logits = model(batch)
            probs = torch.sigmoid(logits).cpu().numpy()
            study_ids.extend(ids)
            all_preds.append(probs)

    import numpy as np
    preds = np.concatenate(all_preds)

    submission = pd.DataFrame(preds, columns=TARGET_COLUMNS)
    submission.insert(0, "study_id", study_ids)
    submission.to_csv(args.output, index=False)
    print(f"Wrote {len(submission)} rows to {args.output}")


if __name__ == "__main__":
    main()
