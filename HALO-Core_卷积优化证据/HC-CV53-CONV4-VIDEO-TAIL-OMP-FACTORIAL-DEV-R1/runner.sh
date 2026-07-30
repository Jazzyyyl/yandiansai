#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/thtf/phytium_vision_turbo
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV53
ID=HC-CV53-CONV4-VIDEO-TAIL-OMP-FACTORIAL-DEV-R1
OUT=${PROJECT}/results/halo_conv/${ID}
VIDEO_OUT=${PROJECT}/videos/output/halo_conv/${ID}
HC52V=${PROJECT}/results/halo_conv/HC-CV52-CONV4-W63-MICROPACK12-ALLOC-PRESERVE-FORMAL-VIDEO-R1
RUNNER=${HC52V}/bin/halo_video_e2e_final
PARAM=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.bin
VIDEO=${PROJECT}/videos/input/open_source/slovenska_street.webm
STATUS=${OUT}/${ID}.status
STARTED_AT=$(date --iso-8601=seconds)

on_exit() {
  code=$?
  mkdir -p "${OUT}"
  {
    printf 'exit_code=%s\n' "${code}"
    printf 'started_at=%s\n' "${STARTED_AT}"
    printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
  } > "${STATUS}"
  exit "${code}"
}
trap on_exit EXIT

required=("${RUNNER}" "${PARAM}" "${MODEL_BIN}" "${VIDEO}" \
  "${HC52V}/decision.txt" "${STAGE}/analyze_hc_cv53_tail_r1.py" \
  "${STAGE}/HC-CV53-CONV4-VIDEO-TAIL-OMP-FACTORIAL-DEV-R1.sh")
for path in "${required[@]}"; do
  test -e "${path}" || { printf 'missing: %s\n' "${path}" >&2; exit 2; }
done
grep -qx DROP_VIDEO_CONV4_W63_MICROPACK12_ALLOC "${HC52V}/decision.txt"
test ! -e "${OUT}" || exit 3
test ! -e "${VIDEO_OUT}" || exit 3
printf '%s  %s\n' \
  3cf75cc147fdbbf12a2a8224f5eb854e0dbb0f2a5735967dcfd02b26e962a7f3 "${RUNNER}" \
  ae8f684c170da8e0ac10f00b62705d51c121a80a05414008c6726491ecd63db5 "${VIDEO}" \
  0e0b1883389a63ed734781f6d911081c20f5f200be4917cd6f4ae053e8768384 "${PARAM}" \
  256b15026159ea4a66a02beb1ccd20abbc6d38622867002ac067a55a3cabdf0b "${MODEL_BIN}" \
  | sha256sum --check --strict

mkdir -p "${OUT}/raw" "${OUT}/logs" "${OUT}/schedstat" "${OUT}/hashes" "${VIDEO_OUT}"
cp "${STAGE}/analyze_hc_cv53_tail_r1.py" "${OUT}/analyze_hc_cv53_tail_r1.py"
cp "${STAGE}/HC-CV53-CONV4-VIDEO-TAIL-OMP-FACTORIAL-DEV-R1.sh" "${OUT}/runner.sh"
{
  date --iso-8601=seconds
  uname -a
  lscpu
  uptime
  free -h
} > "${OUT}/host_preflight.txt"
cat > "${OUT}/protocol.json" <<'JSON'
{
  "schema_version": 1,
  "experiment_id": "HC-CV53-CONV4-VIDEO-TAIL-OMP-FACTORIAL-DEV-R1",
  "status": "DIAGNOSTIC_ONLY_NOT_A_PROMOTION_GATE",
  "parent_failure": "HC52 full-video failed wins, inference-P95 and complete-mean gates on slovenska_street",
  "same_binary": "frozen HC51-linked halo_video_e2e_final for all arms",
  "scene_scope": "first 600 frames of slovenska_street, draw and encode enabled",
  "factors": {
    "conv4": ["C0 stock F63 heuristic", "TILE_N=92 plus micro-pack12 plus allocation preservation"],
    "wait_policy": ["historical video default", "OMP_WAIT_POLICY=PASSIVE plus GOMP_SPINCOUNT=0"]
  },
  "blocks": 3,
  "claim_boundary": "exploratory tail diagnosis only; no deployment or optimization contribution claim"
}
JSON

sample_busy() {
  local t1 i1 t2 i2
  read -r t1 i1 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  sleep 2
  read -r t2 i2 < <(awk '$1~/^cpu[0-7]$/{for(i=2;i<=NF;i++)t+=$i;d+=$5+$6}END{print t,d}' /proc/stat)
  awk -v t1="${t1}" -v i1="${i1}" -v t2="${t2}" -v i2="${i2}" 'BEGIN{dt=t2-t1;di=i2-i1;if(dt<=0)print 100;else printf "%.3f",100*(dt-di)/dt}'
}

wait_quiet() {
  local attempt busy
  for attempt in $(seq 1 12); do
    busy=$(sample_busy)
    printf '%s,%s,%s\n' "$(date --iso-8601=ns)" "${attempt}" "${busy}" >> "${OUT}/admission.csv"
    if awk -v b="${busy}" 'BEGIN{exit !(b<=20)}'; then return 0; fi
    sleep 5
  done
  return 1
}

monitor_schedstat() {
  local pid=$1 destination=$2
  printf 'timestamp_ns,threads,run_ns,wait_ns,timeslices\n' > "${destination}"
  while test -d "/proc/${pid}/task"; do
    local threads=0 run=0 wait=0 slices=0 path r w s
    local -a stats=(/proc/${pid}/task/*/schedstat)
    (( ${#stats[@]} > 0 )) || break
    for path in "${stats[@]}"; do
      if read -r r w s < "${path}" 2>/dev/null; then
        threads=$((threads + 1)); run=$((run + r)); wait=$((wait + w)); slices=$((slices + s))
      fi
    done
    printf '%s,%s,%s,%s,%s\n' "$(date +%s%N)" "${threads}" "${run}" "${wait}" "${slices}" >> "${destination}"
    sleep 0.2
  done
}

run_one() {
  local block=$1 variant=$2
  local output_video=${VIDEO_OUT}/block${block}_${variant}.mp4
  local report=${OUT}/raw/block${block}_${variant}.json
  local stderr_log=${OUT}/logs/block${block}_${variant}.stderr.log
  local sched_log=${OUT}/schedstat/block${block}_${variant}.csv
  local -a extra_env=()
  case "${variant}" in
    cand_default)
      extra_env=(HC_CV46_CONV4_TILE_N=92 HC_CV50_CONV4_MICRO_PACK=1 HC_CV51_CONV4_ALLOC_PRESERVE=1)
      ;;
    c0_default)
      ;;
    cand_passive)
      extra_env=(OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 HC_CV46_CONV4_TILE_N=92 HC_CV50_CONV4_MICRO_PACK=1 HC_CV51_CONV4_ALLOC_PRESERVE=1)
      ;;
    c0_passive)
      extra_env=(OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0)
      ;;
    *) return 2 ;;
  esac
  wait_quiet
  env -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES -u OMP_WAIT_POLICY \
      -u GOMP_CPU_AFFINITY -u GOMP_SPINCOUNT -u HC_CV46_CONV4_TILE_N \
      -u HC_CV50_CONV4_MICRO_PACK -u HC_CV51_CONV4_ALLOC_PRESERVE \
      "${extra_env[@]}" OMP_NUM_THREADS=2 HC_CV39_CONV7_SPARSE_PAD=1 \
      HC_CV44_CONV2_OUTLINED=1 HC_CV46_PHASE_TRACE=1 \
    taskset -c 0-7 "${RUNNER}" --param "${PARAM}" --bin "${MODEL_BIN}" --video "${VIDEO}" \
      --width 1920 --height 1080 --fps 25 --output-video "${output_video}" \
      --output-profile halo_d4 --output-blob out0 --video-reader ffmpeg_linked_yuv420p \
      --preprocess-variant yuv420p_direct_nearest_uv_omp --input-size 640 --threads 8 \
      --preprocess-threads 8 --packing 1 --precision default --warmup 5 --max-frames 600 \
      --conf 0.25 --iou 0.7 --topk 1000 --max-keep 300 --draw 1 \
      > "${report}" 2> "${stderr_log}" &
  local pid=$!
  monitor_schedstat "${pid}" "${sched_log}" &
  local monitor_pid=$!
  set +e
  wait "${pid}"
  local code=$?
  wait "${monitor_pid}" 2>/dev/null
  set -e
  (( code == 0 )) || return "${code}"
  python3 - "${report}" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
assert x['frames'] == 600 and x['reader_status'] == 0 and x['writer_status'] == 0
PY
  ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames \
    -of default=noprint_wrappers=1:nokey=1 "${output_video}" | grep -qx 600
  sha256sum "${output_video}" > "${OUT}/hashes/block${block}_${variant}.sha256"
  printf 'block=%s variant=%s completed\n' "${block}" "${variant}"
}

printf 'timestamp,attempt,busy_percent\n' > "${OUT}/admission.csv"
for block in 1 2 3; do
  case "${block}" in
    1) order='c0_default cand_default c0_passive cand_passive' ;;
    2) order='cand_passive c0_passive cand_default c0_default' ;;
    *) order='cand_default c0_default cand_passive c0_passive' ;;
  esac
  for variant in ${order}; do
    run_one "${block}" "${variant}"
    sleep 1
  done
done

decision=$(python3 "${STAGE}/analyze_hc_cv53_tail_r1.py" --out-dir "${OUT}")
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "${STATUS}")" -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s completed: %s\n' "${ID}" "${decision}"
