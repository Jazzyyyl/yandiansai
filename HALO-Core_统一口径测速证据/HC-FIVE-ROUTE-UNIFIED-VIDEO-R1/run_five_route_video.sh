#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/thtf/phytium_vision_turbo
ID=HC-FIVE-ROUTE-UNIFIED-VIDEO-R1
STAGE=${ROOT}/scripts/experiments/${ID}
OUT=${ROOT}/results/halo_core_deploy/${ID}
VIDEO_OUT=${ROOT}/videos/output/halo_core_five_route/${ID}
STATUS=${OUT}/${ID}.status
STARTED_AT=$(date --iso-8601=seconds)

PYTHON=/usr/bin/python3
ROUTE_PYTHON=/home/thtf/phytium_yolov8n/.venv/bin/python
PY_ROUTE=${STAGE}/python_video_route.py
SUMMARIZER=${STAGE}/summarize_five_route.py
PROTOCOL=${STAGE}/protocol.preregistered.json

PYTORCH_MODEL=${ROOT}/models/raw/yolo11n.pt
ORT_MODEL=${ROOT}/models/onnx/yolo11n_640.onnx
ORIGINAL_PARAM=${ROOT}/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param
ORIGINAL_BIN=${ROOT}/models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin
FINAL_PARAM=${ROOT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.param
FINAL_BIN=${ROOT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1/final/halo_core_hc_cv32_final.ncnn.bin

STOCK_RUNNER=${ROOT}/build/expert_review_ncnn_stock/ncnn_video_e2e
PRELIM_RUNNER=${ROOT}/build/ncnn_runner/ncnn_video_e2e
FINAL_RUNNER=${ROOT}/results/halo_conv/HC-CV44-CONV2-SHAPE-FIRST-FORMAL-VIDEO-R1/bin/halo_video_e2e_final
STOCK_LIB=/home/thtf/opt/ncnn_20240410_stock_review/build-cpu/src/libncnn.a
PRELIM_LIB=/home/thtf/opt/ncnn_20240410/build-cpu/src/libncnn.a
FINAL_LIB=/home/thtf/opt/halo_conv_20260729/HC-CV44-conv2-shape-first-r1/build-release-hc-cv44-dev-r1/src/libncnn.a

THREADS=8
WARMUP=5
CONF=0.25
IOU=0.7
MAX_KEEP=300
IDLE_BUSY_MAX_PERCENT=20.0
IDLE_MAX_ATTEMPTS=12

declare -A VIDEOS=(
  [hanoi_traffic]="${ROOT}/videos/input/open_source/hanoi_traffic.ogv"
  [north_beach_roundabout]="${ROOT}/videos/input/open_source/north_beach_roundabout.ogv"
  [slovenska_street]="${ROOT}/videos/input/open_source/slovenska_street.webm"
)

on_exit() {
  local code=$?
  trap - EXIT
  if [[ -d "${OUT}" ]]; then
    {
      printf 'experiment_id=%s\n' "${ID}"
      printf 'exit_code=%s\n' "${code}"
      printf 'started_at=%s\n' "${STARTED_AT}"
      printf 'finished_at=%s\n' "$(date --iso-8601=seconds)"
    } > "${STATUS}"
  fi
  exit "${code}"
}
trap on_exit EXIT

cd "${ROOT}"
test ! -e "${OUT}" || { echo "formal output already exists: ${OUT}" >&2; exit 3; }
test ! -e "${VIDEO_OUT}" || { echo "formal video output already exists: ${VIDEO_OUT}" >&2; exit 3; }
for required in \
  "${PY_ROUTE}" "${SUMMARIZER}" "${PROTOCOL}" "${ROUTE_PYTHON}" \
  "${PYTORCH_MODEL}" "${ORT_MODEL}" "${ORIGINAL_PARAM}" "${ORIGINAL_BIN}" \
  "${FINAL_PARAM}" "${FINAL_BIN}" "${STOCK_RUNNER}" "${PRELIM_RUNNER}" "${FINAL_RUNNER}" \
  "${STOCK_LIB}" "${PRELIM_LIB}" "${FINAL_LIB}" \
  "${VIDEOS[hanoi_traffic]}" "${VIDEOS[north_beach_roundabout]}" "${VIDEOS[slovenska_street]}"; do
  test -f "${required}" || { echo "missing required artifact: ${required}" >&2; exit 2; }
done

mkdir -p "${OUT}/meta" "${OUT}/raw" "${OUT}/logs" "${VIDEO_OUT}"
cp "${PROTOCOL}" "${OUT}/protocol.preregistered.json"
exec > >(tee -a "${OUT}/controller.log") 2>&1

echo "[${ID}] preflight: verify clean stock base and registered source hashes"
test "$(git -C /home/thtf/opt/ncnn_20240410_stock_review rev-parse HEAD)" = "56775de50990ab7f16627efdcf5529b49541206f"
test -z "$(git -C /home/thtf/opt/ncnn_20240410_stock_review status --porcelain -uno)"
printf '%s  %s\n' 37c5cee5c687bbdf6d20cf754e1d1fbbc4e4f2368bd63fa321aae727e2996778 "${VIDEOS[hanoi_traffic]}" | sha256sum -c -
printf '%s  %s\n' 458b66db2cb188e58aa6bce12d446721a6467d30d5fc8c52c1891a2a877b7d6a "${VIDEOS[north_beach_roundabout]}" | sha256sum -c -
printf '%s  %s\n' ae8f684c170da8e0ac10f00b62705d51c121a80a05414008c6726491ecd63db5 "${VIDEOS[slovenska_street]}" | sha256sum -c -

uname -a > "${OUT}/meta/uname.txt"
lscpu > "${OUT}/meta/lscpu.txt"
git -C /home/thtf/opt/ncnn_20240410_stock_review status --porcelain -uno > "${OUT}/meta/stock_git_status.txt"
git -C /home/thtf/opt/ncnn_20240410 status --porcelain -uno > "${OUT}/meta/preliminary_git_status.txt"

for scene in hanoi_traffic north_beach_roundabout slovenska_street; do
  video=${VIDEOS[$scene]}
  "${PYTHON}" - "${video}" "${OUT}/meta/${scene}.json" <<'PY'
import hashlib
import json
import pathlib
import subprocess
import sys
from fractions import Fraction

video, output = sys.argv[1:]
data = json.loads(subprocess.check_output([
    "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
    "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames,duration",
    "-show_entries", "format=duration,size", "-of", "json", video,
], text=True))
stream = data["streams"][0]
rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "25/1"
try:
    fps = float(Fraction(rate))
except Exception:
    fps = 25.0
path = pathlib.Path(video)
digest = hashlib.sha256()
with path.open("rb") as handle:
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
report = {
    "path": video,
    "bytes": path.stat().st_size,
    "sha256": digest.hexdigest(),
    "width": int(stream["width"]),
    "height": int(stream["height"]),
    "fps": fps,
    "source_frames": int(stream["nb_read_frames"]),
    "duration": float(stream.get("duration") or data.get("format", {}).get("duration") or 0.0),
}
pathlib.Path(output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
PY
done

"${PYTHON}" - "${OUT}" \
  "${PY_ROUTE}" "${SUMMARIZER}" "${PROTOCOL}" "${ROUTE_PYTHON}" \
  "${PYTORCH_MODEL}" "${ORT_MODEL}" "${ORIGINAL_PARAM}" "${ORIGINAL_BIN}" \
  "${FINAL_PARAM}" "${FINAL_BIN}" "${STOCK_RUNNER}" "${PRELIM_RUNNER}" "${FINAL_RUNNER}" \
  "${STOCK_LIB}" "${PRELIM_LIB}" "${FINAL_LIB}" <<'PY'
import hashlib
import json
import pathlib
import platform
import subprocess
import sys
import time

out = pathlib.Path(sys.argv[1])
paths = [pathlib.Path(item) for item in sys.argv[2:]]
def artifact(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
manifest = {
    "schema_version": 1,
    "timestamp": time.strftime("%FT%T%z"),
    "machine": platform.machine(),
    "compiler": subprocess.check_output(["/usr/bin/c++", "--version"], text=True).splitlines()[0],
    "artifacts": [artifact(path) for path in paths],
}
(out / "manifest.pre.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

wait_for_quiet() {
  local scene=$1 route=$2 restart=$3 attempt=1
  while (( attempt <= IDLE_MAX_ATTEMPTS )); do
    if "${PYTHON}" - "${OUT}/system_state.jsonl" "${scene}" "${route}" "${restart}" "${attempt}" "${IDLE_BUSY_MAX_PERCENT}" <<'PY'
import json
import os
import pathlib
import sys
import time

log_path, scene, route, restart, attempt, limit = sys.argv[1:]
def snapshot():
    rows = {}
    for line in pathlib.Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields and fields[0].startswith("cpu") and fields[0] != "cpu":
            try:
                cpu = int(fields[0][3:])
            except ValueError:
                continue
            if 0 <= cpu <= 7:
                rows[cpu] = [int(value) for value in fields[1:]]
    return rows
first = snapshot()
time.sleep(2.0)
second = snapshot()
busy_delta = 0
total_delta = 0
for cpu in sorted(set(first) & set(second)):
    deltas = [max(0, b - a) for a, b in zip(first[cpu], second[cpu])]
    total = sum(deltas)
    idle = (deltas[3] if len(deltas) > 3 else 0) + (deltas[4] if len(deltas) > 4 else 0)
    total_delta += total
    busy_delta += max(0, total - idle)
busy = busy_delta / total_delta * 100.0 if total_delta else 100.0
frequency = {}
for cpu in range(8):
    path = pathlib.Path("/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq" % cpu)
    if path.exists():
        try:
            frequency[str(cpu)] = int(path.read_text().strip())
        except Exception:
            pass
record = {
    "timestamp": time.strftime("%FT%T%z"),
    "scene": scene,
    "route": route,
    "restart": int(restart),
    "attempt": int(attempt),
    "cpu_0_7_busy_percent": busy,
    "load_average": list(os.getloadavg()),
    "frequency_khz": frequency,
    "passed": busy <= float(limit),
}
with pathlib.Path(log_path).open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(record, sort_keys=True) + "\n")
print("IDLE scene=%s route=%s rep=%s attempt=%s busy=%.2f%%" % (scene, route, restart, attempt, busy))
raise SystemExit(0 if record["passed"] else 1)
PY
    then
      return 0
    fi
    attempt=$((attempt + 1))
    sleep 5
  done
  echo "idle gate failed for ${scene}/${route}/rep${restart}" >&2
  return 1
}

run_one() {
  local scene=$1 route=$2 restart=$3
  local video=${VIDEOS[$scene]}
  local width height fps source_frames
  read -r width height fps source_frames < <("${PYTHON}" - "${OUT}/meta/${scene}.json" <<'PY'
import json
import sys
d = json.load(open(sys.argv[1]))
print(d["width"], d["height"], "%.9f" % d["fps"], d["source_frames"])
PY
  )
  local stem=${scene}_${route}_rep${restart}
  local json_path=${OUT}/raw/${stem}.json
  local output_video=${VIDEO_OUT}/${stem}.mp4
  local stdout_log=${OUT}/logs/${stem}.stdout.log
  local stderr_log=${OUT}/logs/${stem}.stderr.log
  local encoder_log=${OUT}/logs/${stem}.encoder.stderr.log
  local start_ns end_ns

  wait_for_quiet "${scene}" "${route}" "${restart}"
  echo "[${ID}] START scene=${scene} route=${route} restart=${restart}"
  start_ns=$(date +%s%N)
  case "${route}" in
    pytorch_original)
      env OMP_NUM_THREADS=${THREADS} OPENBLAS_NUM_THREADS=${THREADS} MKL_NUM_THREADS=${THREADS} NUMEXPR_NUM_THREADS=${THREADS} \
        "${ROUTE_PYTHON}" "${PY_ROUTE}" --engine pytorch --route "${route}" --model "${PYTORCH_MODEL}" \
          --video "${video}" --output-video "${output_video}" --output-json "${json_path}" --encoder-log "${encoder_log}" \
          --input-size 640 --threads ${THREADS} --warmup ${WARMUP} --max-frames 0 \
          --conf ${CONF} --iou ${IOU} --max-keep ${MAX_KEEP} --draw 1 \
          --width "${width}" --height "${height}" --fps "${fps}" --expected-frames "${source_frames}" \
          > "${stdout_log}" 2> "${stderr_log}"
      ;;
    ort_original)
      "${ROUTE_PYTHON}" "${PY_ROUTE}" --engine ort --route "${route}" --model "${ORT_MODEL}" \
        --video "${video}" --output-video "${output_video}" --output-json "${json_path}" --encoder-log "${encoder_log}" \
        --input-size 640 --threads ${THREADS} --warmup ${WARMUP} --max-frames 0 \
        --conf ${CONF} --iou ${IOU} --max-keep ${MAX_KEEP} --draw 1 \
        --width "${width}" --height "${height}" --fps "${fps}" --expected-frames "${source_frames}" \
        > "${stdout_log}" 2> "${stderr_log}"
      ;;
    ncnn_stock_default)
      "${STOCK_RUNNER}" --param "${ORIGINAL_PARAM}" --bin "${ORIGINAL_BIN}" --video "${video}" \
        --width "${width}" --height "${height}" --fps "${fps}" --output-video "${output_video}" \
        --input-size 640 --warmup ${WARMUP} --max-frames 0 --conf ${CONF} --iou ${IOU} \
        --max-keep ${MAX_KEEP} --draw 1 > "${json_path}" 2> "${stderr_log}"
      ;;
    ncnn_preliminary_final)
      "${PRELIM_RUNNER}" --param "${ORIGINAL_PARAM}" --bin "${ORIGINAL_BIN}" --video "${video}" \
        --width "${width}" --height "${height}" --fps "${fps}" --output-video "${output_video}" \
        --output-profile out0_baseline --output-blob out0 --video-reader pipe --preprocess-variant current_scalar \
        --input-size 640 --threads ${THREADS} --preprocess-threads 0 --packing 1 --warmup ${WARMUP} \
        --max-frames 0 --conf ${CONF} --iou ${IOU} --max-keep ${MAX_KEEP} --draw 1 \
        > "${json_path}" 2> "${stderr_log}"
      ;;
    halo_hc_cv44_final)
      env -u OMP_DYNAMIC -u OMP_PROC_BIND -u OMP_PLACES -u OMP_WAIT_POLICY \
          -u GOMP_CPU_AFFINITY -u GOMP_SPINCOUNT OMP_NUM_THREADS=2 \
          HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 \
        taskset -c 0-7 "${FINAL_RUNNER}" --param "${FINAL_PARAM}" --bin "${FINAL_BIN}" --video "${video}" \
          --width "${width}" --height "${height}" --fps "${fps}" --output-video "${output_video}" \
          --output-profile halo_d4 --output-blob out0 --video-reader ffmpeg_linked_yuv420p \
          --preprocess-variant yuv420p_direct_nearest_uv_omp --input-size 640 --threads 8 \
          --preprocess-threads 8 --packing 1 --precision default --warmup ${WARMUP} --max-frames 0 \
          --conf ${CONF} --iou ${IOU} --topk 1000 --max-keep ${MAX_KEEP} --draw 1 \
          > "${json_path}" 2> "${stderr_log}"
      ;;
    *)
      echo "unknown route: ${route}" >&2
      return 2
      ;;
  esac
  end_ns=$(date +%s%N)

  ffprobe -v error -select_streams v:0 -count_frames \
    -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames,duration \
    -show_entries format=duration,size -of json "${output_video}" > "${OUT}/raw/${stem}.ffprobe.json"
  sha256sum "${output_video}" > "${OUT}/raw/${stem}.video.sha256"
  "${PYTHON}" - "${start_ns}" "${end_ns}" "${json_path}" "${OUT}/raw/${stem}.ffprobe.json" \
    "${OUT}/raw/${stem}.wall.json" "${source_frames}" <<'PY'
import json
import pathlib
import sys

start_ns, end_ns, report_path, probe_path, wall_path, expected = sys.argv[1:]
report = json.load(open(report_path))
probe = json.load(open(probe_path))
frames = int(report.get("frames", 0) or 0)
output_frames = int(probe["streams"][0].get("nb_read_frames") or 0)
reader_status = int(report.get("reader_status", 0) or 0)
writer_status = int(report.get("writer_status", 0) or 0)
expected = int(expected)
wall_ms = (int(end_ns) - int(start_ns)) / 1.0e6
data = {
    "wall_ms_including_startup_warmup_finalize": wall_ms,
    "frames": frames,
    "output_frames": output_frames,
    "fps_wall": frames * 1000.0 / wall_ms if wall_ms else 0.0,
}
pathlib.Path(wall_path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
if frames != expected or output_frames != expected or reader_status != 0 or writer_status != 0:
    raise SystemExit(
        "completeness failure: frames=%d output=%d expected=%d reader=%d writer=%d"
        % (frames, output_frames, expected, reader_status, writer_status)
    )
timing = report["timing"]
inference = float(timing["inference"]["mean_ms"])
post = float(timing.get("model_post", {}).get("mean_ms", 0.0) or 0.0)
if post == 0.0:
    post = inference + float(timing.get("postprocess", {}).get("mean_ms", 0.0) or 0.0)
total = float(timing["total"]["mean_ms"])
print("DONE frames=%d infer=%.4f model_post=%.4f complete=%.4f wall_fps=%.3f" % (frames, inference, post, total, data["fps_wall"]))
PY
}

echo "[${ID}] formal: 3 scenes x 5 routes x 3 independent process restarts"
for scene in hanoi_traffic north_beach_roundabout slovenska_street; do
  for restart in 1 2 3; do
    case "${restart}" in
      1) order=(pytorch_original ort_original ncnn_stock_default ncnn_preliminary_final halo_hc_cv44_final) ;;
      2) order=(ncnn_preliminary_final halo_hc_cv44_final pytorch_original ort_original ncnn_stock_default) ;;
      3) order=(ort_original ncnn_stock_default ncnn_preliminary_final halo_hc_cv44_final pytorch_original) ;;
    esac
    for route in "${order[@]}"; do
      run_one "${scene}" "${route}" "${restart}"
    done
  done
done

echo "[${ID}] summarize and freeze evidence"
"${PYTHON}" "${SUMMARIZER}" --out "${OUT}" --video-out "${VIDEO_OUT}" \
  > "${OUT}/summary.stdout.log" 2> "${OUT}/summary.stderr.log"
cat "${OUT}/summary.stdout.log"

"${PYTHON}" - "${OUT}/manifest.pre.json" "${OUT}/manifest.post.json" <<'PY'
import hashlib
import json
import pathlib
import sys
import time

source, output = map(pathlib.Path, sys.argv[1:])
manifest = json.loads(source.read_text(encoding="utf-8"))
for artifact in manifest["artifacts"]:
    path = pathlib.Path(artifact["path"])
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    artifact["post_sha256"] = digest.hexdigest()
    artifact["unchanged_during_experiment"] = artifact["sha256"] == artifact["post_sha256"]
manifest["post_timestamp"] = time.strftime("%FT%T%z")
manifest["all_unchanged"] = all(item["unchanged_during_experiment"] for item in manifest["artifacts"])
output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
if not manifest["all_unchanged"]:
    raise SystemExit("an input artifact changed during formal timing")
PY

sha256sum \
  "${OUT}/protocol.preregistered.json" "${OUT}/manifest.pre.json" "${OUT}/manifest.post.json" \
  "${OUT}/report.json" "${OUT}/summary.csv" "${OUT}/report.md" \
  > "${OUT}/final_artifacts.sha256"
cat "${OUT}/report.md"
echo "[${ID}] COMPLETE"
