#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

bash "$ROOT/scripts/125_d3_centeraware_phytium_gate.sh" \
  --param "models/ncnn/d3/d3_decodeaware9_centeraware_ft20_img576_ncnn_model/model.ncnn.param" \
  --bin "models/ncnn/d3/d3_decodeaware9_centeraware_ft20_img576_ncnn_model/model.ncnn.bin" \
  --centers "0 1 2 3 4 5 6 7 8 9 12 15" \
  --prefix "d3_centeraware_true_traincenters"

bash "$ROOT/scripts/125_d3_centeraware_phytium_gate.sh" \
  --param "models/ncnn/d3/d3_decodeaware9_centeraware_auto_hybrid_f075_l8_img576_ncnn_model/model.ncnn.param" \
  --bin "models/ncnn/d3/d3_decodeaware9_centeraware_auto_hybrid_f075_l8_img576_ncnn_model/model.ncnn.bin" \
  --centers "0 1 2 3 4 5 6 7 8 10.3333 12.6667 15" \
  --prefix "d3_centeraware_auto_hybrid_f075_l8"

