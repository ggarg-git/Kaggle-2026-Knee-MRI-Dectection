"""
Raw MRI (DICOM/NIfTI) -> cached compact tensors.

Run this ONCE per data version, save the output as a Kaggle Dataset, and
never re-decode raw volumes inside a training loop — GPU quota is scarce
on the free tier, decoding is CPU-bound and shouldn't eat into it
repeatedly across epochs or experiments.

Local usage (on a tiny sample, to debug the logic):
    python -m src.preprocess --input data/sample --output data/cache --img-size 128

Kaggle usage (Notebook A, full dataset):
    python -m src.preprocess --input /kaggle/input/<comp>/train --output /kaggle/working/cache
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def load_series(study_dir: Path) -> np.ndarray:
    """
    Load one MRI series (DICOM stack or NIfTI) into a numpy array.

    TODO: implement using pydicom (DICOM) or nibabel (NIfTI) depending on
    what format this competition's data is distributed in — check a
    sample study directory before writing this out fully.
    """
    raise NotImplementedError("Fill in once data format is confirmed from a sample study.")


def resize_and_normalize(volume: np.ndarray, size: int) -> np.ndarray:
    """
    Resize each slice to (size, size) and normalize intensities to [0, 1].
    Keep this deterministic — no random augmentation here; augmentation
    belongs in data.py at __getitem__ time, not baked into the cache.
    """
    raise NotImplementedError


def preprocess_study(study_dir: Path, out_dir: Path, img_size: int) -> None:
    volume = load_series(study_dir)
    volume = resize_and_normalize(volume, img_size)
    out_path = out_dir / f"{study_dir.name}.npy"
    np.save(out_path, volume.astype(np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--img-size", type=int, default=128)
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    study_dirs = sorted(p for p in in_dir.iterdir() if p.is_dir())
    print(f"Found {len(study_dirs)} studies in {in_dir}")

    for i, study_dir in enumerate(study_dirs):
        preprocess_study(study_dir, out_dir, args.img_size)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(study_dirs)} done")

    print(f"Done. Cached tensors written to {out_dir}")


if __name__ == "__main__":
    main()
