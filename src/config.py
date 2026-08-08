"""
Load a yaml experiment config into a plain dict.

Kept deliberately simple (no dataclasses/pydantic dependency) so this
runs unmodified on local Python, Kaggle training notebooks, and the
internet-off Kaggle submission notebook alike.

Usage:
    from src.config import load_config
    cfg = load_config("configs/baseline.yaml")
"""
from __future__ import annotations

import yaml
from pathlib import Path


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


TARGET_COLUMNS = [
    "acl_tear",
    "mcl_injury",
    "lcl_injury",
    "pcl_injury",
    "medial_meniscus_tear",
    "lateral_meniscus_tear",
    "cartilage_loss",
    "bone_marrow_lesion",
    "fracture",
    "effusion",
    "baker_cyst",
    "other_abnormality",
]
# NOTE: placeholder names — replace with the exact 12 target column names
# from the competition's train labels file before training. Centralizing
# them here means every module (data.py, train.py, infer.py) stays in sync.
