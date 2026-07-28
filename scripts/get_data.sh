#!/usr/bin/env bash
#
# get_data.sh — locate and validate the person-detection dataset.
#
# -----------------------------------------------------------------------------
# DATA DISCLAIMER
# -----------------------------------------------------------------------------
# The dataset used to train and evaluate this model was provided as part of a
# university course. Its licensing and redistribution terms are NOT established,
# so the images and ground-truth annotations are deliberately NOT included in
# this repository and cannot be downloaded by this script.
#
# To run training or evaluation you must supply the dataset yourself and place
# it in the layout below. This script only VALIDATES that layout — it never
# downloads, moves, or writes any dataset files.
# -----------------------------------------------------------------------------
#
# Expected layout (default DATA_ROOT = ./data; override with MMP_DATA_ROOT):
#
#   $DATA_ROOT/
#   ├── train/   <id>.jpg  +  <id>.gt_data.txt
#   ├── val/     <id>.jpg  +  <id>.gt_data.txt
#   └── test/    <id>.jpg               (images only — no ground truth)
#
# Ground-truth format: one object per line, space-separated float pixel coords
#   <x1> <y1> <x2> <y2>
#
# Usage:
#   bash scripts/get_data.sh
#   MMP_DATA_ROOT=/path/to/data bash scripts/get_data.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${MMP_DATA_ROOT:-$REPO_ROOT/data}"

echo "Expecting dataset at: $DATA_ROOT"
echo "(override with: MMP_DATA_ROOT=/your/path bash scripts/get_data.sh)"
echo

missing=0
for split in train val test; do
  dir="$DATA_ROOT/$split"
  if [ ! -d "$dir" ]; then
    echo "  MISSING  $split/   (directory not found)"
    missing=1
    continue
  fi
  n_jpg=$(find "$dir" -maxdepth 1 -name '*.jpg' | wc -l | tr -d ' ')
  n_gt=$(find "$dir" -maxdepth 1 -name '*.gt_data.txt' | wc -l | tr -d ' ')
  echo "  OK       $split/   images=$n_jpg  gt_files=$n_gt"
done

echo
if [ "$missing" -ne 0 ]; then
  echo "Dataset incomplete. Place the data as shown above, then re-run this script."
  echo "See the DATA DISCLAIMER at the top of this file for why it is not bundled."
  exit 1
fi

echo "Dataset layout looks valid. You can now run:  python -m ssd.train"
