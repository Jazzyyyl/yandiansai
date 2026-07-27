#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ONNX=""
OUT_PREFIX=""
FP16_STORAGE=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --onnx) ONNX="$2"; shift 2 ;;
    --out-prefix) OUT_PREFIX="$2"; shift 2 ;;
    --fp16-storage) FP16_STORAGE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$ONNX" ] || [ -z "$OUT_PREFIX" ]; then
  echo "Usage: bash scripts/11_convert_ncnn.sh --onnx MODEL.onnx --out-prefix models/ncnn/name [--fp16-storage]" >&2
  exit 2
fi

find_tool() {
  local name="$1"
  if [ -n "${NCNN_BIN_DIR:-}" ]; then
    local old_ifs="$IFS"
    IFS=':'
    for dir in $NCNN_BIN_DIR; do
      if [ -x "$dir/$name" ]; then
        IFS="$old_ifs"
        printf '%s\n' "$dir/$name"
        return 0
      fi
    done
    IFS="$old_ifs"
  fi
  command -v "$name" 2>/dev/null || true
}

ONNX2NCNN="$(find_tool onnx2ncnn)"
NCNNOPTIMIZE="$(find_tool ncnnoptimize)"

if [ -z "$ONNX2NCNN" ]; then
  echo "onnx2ncnn not found. Set NCNN_BIN_DIR or add ncnn tools to PATH." >&2
  exit 127
fi

mkdir -p "$(dirname "$OUT_PREFIX")" "$ROOT/results/json"
RAW_PARAM="${OUT_PREFIX}.param"
RAW_BIN="${OUT_PREFIX}.bin"
OPT_PARAM="${OUT_PREFIX}.opt.param"
OPT_BIN="${OUT_PREFIX}.opt.bin"

"$ONNX2NCNN" "$ONNX" "$RAW_PARAM" "$RAW_BIN"

if [ -n "$NCNNOPTIMIZE" ]; then
  if [ "$FP16_STORAGE" -eq 1 ]; then
    echo "Warning: this ncnnoptimize CLI does not expose fp16-storage directly; running fp32 optimize." >&2
  fi
  "$NCNNOPTIMIZE" "$RAW_PARAM" "$RAW_BIN" "$OPT_PARAM" "$OPT_BIN" 0
else
  echo "ncnnoptimize not found; keeping raw ncnn files." >&2
  cp "$RAW_PARAM" "$OPT_PARAM"
  cp "$RAW_BIN" "$OPT_BIN"
fi

"$PYTHON_BIN" - "$ONNX" "$OUT_PREFIX" "$ONNX2NCNN" "$NCNNOPTIMIZE" "$FP16_STORAGE" <<'PY'
import json
import sys
from pathlib import Path

onnx, out_prefix, onnx2ncnn, ncnnoptimize, fp16_storage = sys.argv[1:]
manifest = {
    "onnx": onnx,
    "out_prefix": out_prefix,
    "onnx2ncnn": onnx2ncnn,
    "ncnnoptimize": ncnnoptimize,
    "fp16_storage": bool(int(fp16_storage)),
    "files": {
        "param": f"{out_prefix}.param",
        "bin": f"{out_prefix}.bin",
        "optimized_param": f"{out_prefix}.opt.param",
        "optimized_bin": f"{out_prefix}.opt.bin",
    },
}
path = Path("results/json/ncnn_convert_manifest.json")
path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"wrote {path}")
PY

echo "ncnn files written with prefix: $OUT_PREFIX"

