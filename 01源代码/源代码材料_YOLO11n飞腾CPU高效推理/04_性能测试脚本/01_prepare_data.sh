#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

mkdir -p "$ROOT/datasets/calib" "$ROOT/datasets/val_subset" "$ROOT/videos/input"

cat <<EOF
Data directories are ready:
  $ROOT/datasets/calib
  $ROOT/datasets/val_subset
  $ROOT/videos/input

Next:
  - Put 300-1000 calibration images in datasets/calib
  - Put validation subset images/labels in datasets/val_subset
  - Put demo videos in videos/input
EOF

