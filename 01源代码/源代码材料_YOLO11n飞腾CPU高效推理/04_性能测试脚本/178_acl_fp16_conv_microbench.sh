#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

ACL_SRC="${ACL_SRC:-/home/thtf/opt/phytium_accel/src/ComputeLibrary}"
ACL_LIBDIR="${ACL_LIBDIR:-$ACL_SRC/build/build/acl-neon}"
if [ ! -f "$ACL_LIBDIR/libarm_compute.so" ]; then
  ACL_LIBDIR="$ACL_SRC/build/acl-neon"
fi

BIN="$ROOT/results/ablation/acl_fp16_conv_microbench"
RAW_JSON="${RAW_JSON:-$ROOT/results/json/acl_fp16_conv_microbench_raw.json}"
OUT_JSON="${OUT_JSON:-$ROOT/results/json/acl_fp16_conv_microbench.json}"
OUT_CSV="${OUT_CSV:-$ROOT/results/raw_csv/acl_fp16_conv_microbench.csv}"
OUT_MD="${OUT_MD:-$ROOT/docs/report/acl_fp16_conv_microbench.md}"
BRANCH_CSV="${BRANCH_CSV:-$ROOT/results/raw_csv/ncnn_conv_branch_profile_by_shape.csv}"

if [ ! -d "$ACL_SRC/arm_compute" ]; then
  echo "missing ACL source: $ACL_SRC" >&2
  exit 2
fi
if [ ! -f "$ACL_LIBDIR/libarm_compute.so" ]; then
  echo "missing ACL libarm_compute.so: $ACL_LIBDIR" >&2
  echo "Run scripts/177_build_acl_neon.sh first." >&2
  exit 2
fi

mkdir -p "$(dirname "$BIN")" "$(dirname "$RAW_JSON")" "$(dirname "$OUT_CSV")" "$(dirname "$OUT_MD")"

log_cmd "compile ACL FP16 convolution microbench"
g++ -std=c++14 -O3 -fopenmp -march=armv8.2-a+fp16 \
  -I"$ACL_SRC" -I"$ACL_SRC/include" \
  "$ROOT/src/ncnn/acl_fp16_conv_microbench.cpp" \
  -L"$ACL_LIBDIR" -Wl,-rpath,"$ACL_LIBDIR" \
  -larm_compute -larm_compute_core -lpthread -ldl \
  -o "$BIN"

log_cmd "run ACL FP16 convolution microbench"
LD_LIBRARY_PATH="$ACL_LIBDIR:${LD_LIBRARY_PATH:-}" "$BIN" > "$RAW_JSON"

log_cmd "write ACL FP16 convolution report"
"$PYTHON_BIN" "$ROOT/src/analysis/acl_fp16_conv_microbench_report.py" \
  --raw-json "$RAW_JSON" \
  --branch-csv "$BRANCH_CSV" \
  --out-json "$OUT_JSON" \
  --csv "$OUT_CSV" \
  --md "$OUT_MD"

echo "acl conv raw json: $RAW_JSON"
echo "acl conv json: $OUT_JSON"
echo "acl conv csv: $OUT_CSV"
echo "acl conv md: $OUT_MD"

