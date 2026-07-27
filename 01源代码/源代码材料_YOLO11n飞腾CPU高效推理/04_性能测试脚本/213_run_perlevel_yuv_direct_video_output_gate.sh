#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$ROOT"

OUT_PREFIX="${OUT_PREFIX:-perlevel_yuv_direct_video_output_100f}"
export OUT_PREFIX
export DRAW="${DRAW:-1}"
export BASE_OUTPUT_VIDEO="${BASE_OUTPUT_VIDEO:-videos/output/${OUT_PREFIX}_baseline.mp4}"
export CAND_OUTPUT_VIDEO="${CAND_OUTPUT_VIDEO:-videos/output/${OUT_PREFIX}_candidate.mp4}"

bash "$ROOT/scripts/212_run_perlevel_yuv_direct_video_gate.sh"

