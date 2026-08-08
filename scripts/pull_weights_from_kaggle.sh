#!/usr/bin/env bash
# Pull trained model weights (and any training logs) from a Kaggle Notebook
# A output down to local, for backup / inspection. This is optional —
# weights can also flow Notebook A -> Notebook B entirely within Kaggle
# via "New Dataset from notebook output," never touching your Mac.
#
# Usage:
#   ./scripts/pull_weights_from_kaggle.sh <kaggle-username>/<training-notebook-slug>

set -euo pipefail

if [ $# -ne 1 ]; then
  echo "Usage: $0 <kaggle-username>/<training-notebook-slug>"
  exit 1
fi

NOTEBOOK_REF="$1"
OUT_DIR="weights/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT_DIR"

echo "Pulling output from $NOTEBOOK_REF into $OUT_DIR ..."
kaggle kernels output "$NOTEBOOK_REF" -p "$OUT_DIR"

echo "Done. Weights saved locally to $OUT_DIR (gitignored, not committed)."
