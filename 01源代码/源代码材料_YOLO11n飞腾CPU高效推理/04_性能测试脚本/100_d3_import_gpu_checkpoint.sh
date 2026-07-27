#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

SRC="${SRC:-outputs/d3_regmax_gpu/d3_regmax4_img576_e1_gpu/weights/best.pt}"
NAME="${NAME:-d3_regmax4_img576_e1_gpu_best.pt}"
DEST_DIR="${DEST_DIR:-models/raw/d3_trained_regmax}"
MANIFEST="${MANIFEST:-results/json/d3_imported_gpu_checkpoints.jsonl}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src) SRC="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --dest-dir) DEST_DIR="$2"; shift 2 ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [ ! -f "$SRC" ]; then
  echo "source checkpoint not found: $SRC" >&2
  exit 2
fi

mkdir -p "$DEST_DIR" "$(dirname "$MANIFEST")"
DEST="$DEST_DIR/$NAME"
cp -f "$SRC" "$DEST"

"$PYTHON_BIN" - <<PY
import hashlib, json, time
from pathlib import Path
src = Path("$SRC")
dest = Path("$DEST")
manifest = Path("$MANIFEST")
h = hashlib.sha256(dest.read_bytes()).hexdigest()
row = {
    "timestamp": time.strftime("%F %T"),
    "source": str(src),
    "dest": str(dest),
    "size": dest.stat().st_size,
    "sha256": h,
}
with manifest.open("a", encoding="utf-8") as f:
    f.write(json.dumps(row, ensure_ascii=False) + "\\n")
print(json.dumps(row, ensure_ascii=False, indent=2))
PY

echo "imported checkpoint: $DEST"

