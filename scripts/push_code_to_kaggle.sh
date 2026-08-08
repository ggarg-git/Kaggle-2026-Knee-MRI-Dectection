#!/usr/bin/env bash
# Mirror src/ + configs/ into a Kaggle Dataset so the internet-off
# submission notebook (and the training notebook, for convenience) can
# `sys.path.insert` it without needing git clone.
#
# One-time setup before first run:
#   1. mkdir -p kaggle_code_mirror
#   2. cd kaggle_code_mirror && kaggle datasets init -p .
#   3. Edit the generated dataset-metadata.json:
#        - "title": "knee-mri-src"
#        - "id": "<your-kaggle-username>/knee-mri-src"
#   4. Come back to repo root and run this script.
#
# Every subsequent run just does `kaggle datasets version` to push updates.

set -euo pipefail

MIRROR_DIR="kaggle_code_mirror"

if [ ! -d "$MIRROR_DIR" ]; then
  echo "Error: $MIRROR_DIR not found."
  echo "Run the one-time setup in this script's header comment first."
  exit 1
fi

echo "Syncing src/ and configs/ into $MIRROR_DIR ..."
rm -rf "$MIRROR_DIR/src" "$MIRROR_DIR/configs"
cp -r src "$MIRROR_DIR/src"
cp -r configs "$MIRROR_DIR/configs"

if [ -f "$MIRROR_DIR/dataset-metadata.json" ]; then
  echo "Pushing new version to Kaggle..."
  cd "$MIRROR_DIR"
  kaggle datasets version -m "Update $(date -u +%Y-%m-%dT%H:%M:%SZ)" -p .
else
  echo "No dataset-metadata.json found in $MIRROR_DIR."
  echo "Run 'kaggle datasets init -p $MIRROR_DIR' and fill in title/id first,"
  echo "then run 'kaggle datasets create -p $MIRROR_DIR' once to create it."
  exit 1
fi

echo "Done. Attach this dataset to your Kaggle notebooks as an input."
