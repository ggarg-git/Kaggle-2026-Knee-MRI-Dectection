# RSNA Knee Abnormality Detection

Multimodal (image + radiology report text) model to detect 12 clinically
important knee abnormalities. Macro-averaged AUC-ROC across 12 targets.

## Workflow

This repo is developed locally (Mac, CPU only) and trained on Kaggle
(free GPU quota). See `docs/WORKFLOW.md` for the full rationale.

**Three environments, three jobs:**

| Where | Job |
|---|---|
| Local (Mac) | Write/debug code, EDA on a small data sample, git history |
| Kaggle Notebook A ("training", internet ON) | Real training runs on full data, GPU |
| Kaggle Notebook B ("submission", internet OFF) | Inference only, produces `submission.csv` |

Code moves from GitHub -> Kaggle via a **Kaggle Dataset mirror** (see
`scripts/push_code_to_kaggle.sh`), since the submission notebook cannot
reach the internet and therefore cannot `git clone`.

Trained weights move from Notebook A -> Notebook B via a **Kaggle Dataset
output** (see `scripts/push_weights_to_kaggle.sh` for the local-download
variant, or just use "New Dataset from notebook output" in the Kaggle UI).

## Repo structure

```
src/                  importable Python modules (the actual pipeline)
  config.py           config loading (yaml -> dict/dataclass)
  data.py              Dataset classes (image + text)
  preprocess.py        raw DICOM/NIfTI -> cached tensors
  models.py             vision / text / fusion model definitions
  train.py               training loop entrypoint
  infer.py                inference entrypoint -> submission.csv
configs/                 yaml experiment configs
notebooks/                EDA / scratch only, nothing load-bearing
scripts/                    Kaggle API push/pull helpers
submission/                 thin Kaggle submission notebook wrapper
```

## Setup (local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Kaggle API auth (one-time, local)

1. Kaggle -> Account -> "Create New API Token" -> downloads `kaggle.json`
2. `mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json`
3. `chmod 600 ~/.kaggle/kaggle.json`

Never commit `kaggle.json` — it's already in `.gitignore`.

## Pushing code to Kaggle

```bash
./scripts/push_code_to_kaggle.sh
```

This mirrors `src/` + `configs/` into a private Kaggle Dataset that both
Notebook A and Notebook B attach as a read-only input.
