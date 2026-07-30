#!/usr/bin/env bash
set -euo pipefail
PROJECT=/home/thtf/phytium_vision_turbo
RUN_ID=HC-CV56-CONV4-DIRECT-PACKED-B-PHASE-R2
STAGE=${PROJECT}/scripts/conv_optimization/HC-CV56-R2
OUT=${PROJECT}/results/halo_conv/${RUN_ID}
BASE_SRC=/home/thtf/opt/halo_conv_20260729/HC-CV51-conv4-w63-micropack12-alloc-r1
SRC=/home/thtf/opt/halo_conv_20260729/HC-CV56-conv4-direct-packed-b-r2
BUILD=${SRC}/build-release-hc-cv56-r2
HC32=${PROJECT}/results/halo_conv/HC-CV32-CONV1-FINAL-R1
HC55=${PROJECT}/results/halo_conv/HC-CV55A-CONV4-DEDICATED-THREADS-DEV-R1
PARAM=${HC32}/final/halo_core_hc_cv32_final.ncnn.param
MODEL_BIN=${HC32}/final/halo_core_hc_cv32_final.ncnn.bin
INPUTS=${PROJECT}/results/ablation/ncnn_video_input_tensors.bin
BENCH_SRC=${PROJECT}/src/ncnn/ncnn_infer_bench.cpp
DUMP_SRC=${PROJECT}/src/ncnn/ncnn_dump_output.cpp
BATCH_SRC=${PROJECT}/scripts/conv_optimization/HC-CV24/ncnn_batch_output_stream.cpp
STATUS=${OUT}/${RUN_ID}.status
STARTED_AT=$(date --iso-8601=seconds)
on_exit(){ code=$?; mkdir -p "${OUT}"; printf 'exit_code=%s\nstarted_at=%s\nfinished_at=%s\n' "$code" "$STARTED_AT" "$(date --iso-8601=seconds)" > "$STATUS"; exit "$code"; }
trap on_exit EXIT

for p in "${BASE_SRC}/.git" "${PARAM}" "${MODEL_BIN}" "${INPUTS}" "${BENCH_SRC}" "${DUMP_SRC}" "${BATCH_SRC}" \
 "${STAGE}/apply_hc_cv56.py" "${STAGE}/analyze_hc_cv56_phase_r1.py" "${STAGE}/protocol_r2.json"; do test -e "$p" || exit 2; done
grep -qx DROP_HC55A_DEDICATED_THREADS "${HC55}/decision.txt"
test ! -e "${OUT}" && test ! -e "${SRC}"
mkdir -p "${OUT}"/{bin,correctness/synthetic,correctness/fixed100,logs,phase,trace,source_snapshot}
cp "${STAGE}/protocol_r2.json" "${OUT}/protocol.json"
cp "${STAGE}/prepare_hc_cv56_r2.py" "${OUT}/"
cp "${STAGE}/apply_hc_cv56.py" "${STAGE}/analyze_hc_cv56_phase_r1.py" "${OUT}/"
cp "${STAGE}/HC-CV56-CONV4-DIRECT-PACKED-B-PHASE-R2.sh" "${OUT}/runner.sh"
mkdir -p "${SRC}"
tar -C "${BASE_SRC}" --exclude='./build-*' --exclude='./dev-bin' -cf - . | tar -C "${SRC}" -xf -
python3 "${STAGE}/apply_hc_cv56.py" "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h"
cp "${BASE_SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" "${OUT}/source_snapshot/parent_header.h"
cp "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" "${OUT}/source_snapshot/candidate_header.h"
diff -u "${OUT}/source_snapshot/parent_header.h" "${OUT}/source_snapshot/candidate_header.h" > "${OUT}/HC-CV56-INCREMENTAL-SOURCE-R2.patch" || true
python3 - "${OUT}/source_snapshot/candidate_header.h" "${OUT}/source_audit.json" <<'PY'
import json,pathlib,sys
s=pathlib.Path(sys.argv[1]).read_text()
checks={
 'exact_shape_guard':'M == 8 && N == 729 && K == 16 && outw == 160 && outh == 160' in s,
 'direct_env_once':s.count('HC_CV56_CONV4_DIRECT_PACK') == 1,
 'optional_bt_parameter':'Mat* hc_cv56_BT = 0' in s,
 'eight_constant_lane_stores':all(f'value, {i})' in s for i in range(8)),
 'direct_call_passes_bt':'1, &BT_micro);' in s,
 'control_transpose_retained':'conv3x3s1_winograd_transpose_pack_B_tile_fp16(B_micro, BT_micro' in s,
 'full_dummy_allocation_retained':'const int scratch_n = hc_cv51_alloc_preserve ? TILE_N : MICRO_N;' in s,
 'arithmetic_expression_count_matches_parent':s.count('float16x8_t _tmp12a = vfmaq_laneq_f16(vaddq_f16(_r2, _r6)') == 2,
}
assert all(checks.values()),checks
pathlib.Path(sys.argv[2]).write_text(json.dumps(checks,indent=2)+'\n')
PY
{ date --iso-8601=seconds; uname -a; lscpu; uptime; free -h; ps -eo pid,psr,pcpu,pmem,comm,args --sort=-pcpu | head -80; } > "${OUT}/host_preflight.txt"

cmake -S "${SRC}" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_BENCHMARK=OFF \
 -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_OPENMP=ON -DNCNN_RUNTIME_CPU=ON -DNCNN_ARM82=ON -DNCNN_ARM82DOT=ON \
 -DNCNN_ARM82FP16FML=ON -DNCNN_INT8=ON -DNCNN_BF16=ON -DNCNN_BENCHMARK=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
 > "${OUT}/logs/cmake.stdout.log" 2> "${OUT}/logs/cmake.stderr.log"
cmake --build "${BUILD}" --target ncnn -- -j8 > "${OUT}/logs/build.stdout.log" 2> "${OUT}/logs/build.stderr.log"
compile_runner(){ /usr/bin/c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 -I"${SRC}/src" -I"${BUILD}/src" "$1" -o "$2" \
 "${BUILD}/src/libncnn.a" -lpthread /usr/lib/gcc/aarch64-linux-gnu/9/libgomp.so /usr/lib/aarch64-linux-gnu/libpthread.so > "${OUT}/logs/$3.stdout.log" 2> "${OUT}/logs/$3.stderr.log"; }
compile_runner "${BENCH_SRC}" "${OUT}/bin/ncnn_infer_bench_hc_cv56" bench_build
compile_runner "${DUMP_SRC}" "${OUT}/bin/ncnn_dump_output_hc_cv56" dump_build
compile_runner "${BATCH_SRC}" "${OUT}/bin/ncnn_batch_output_stream_hc_cv56" batch_build

common=(HC_CV39_CONV7_SPARSE_PAD=1 HC_CV44_CONV2_OUTLINED=1 HC_CV46_CONV4_TILE_N=92 HC_CV50_CONV4_MICRO_PACK=1 \
 HC_CV51_CONV4_ALLOC_PRESERVE=1 OMP_DYNAMIC=FALSE OMP_NUM_THREADS=8 OMP_PROC_BIND=FALSE)
run_env(){ route=$1; shift; if [[ "$route" = direct ]]; then env -u OMP_WAIT_POLICY -u GOMP_SPINCOUNT "${common[@]}" HC_CV56_CONV4_DIRECT_PACK=1 "$@"; \
 else env -u OMP_WAIT_POLICY -u GOMP_SPINCOUNT -u HC_CV56_CONV4_DIRECT_PACK -u HC_CV56_TRACE "${common[@]}" "$@"; fi; }

fills=('zero:0' 'one:1' 'minus_one:-1' 'quarter:0.25' 'minus_quarter:-0.25' 'probe:0.01337' 'large:3.5')
for item in "${fills[@]}"; do name=${item%%:*}; fill=${item#*:}; for output in 11 12 out0; do
 for route in c3 direct; do bin=${OUT}/correctness/synthetic/${name}_${output}_${route}.bin; run_env "$route" timeout 120 taskset -c 0-7 \
  "${OUT}/bin/ncnn_dump_output_hc_cv56" --param "${PARAM}" --bin "${MODEL_BIN}" --input in0 --output "$output" --input-size 640 \
  --threads 8 --packing 1 --precision default --fill "$fill" --out-bin "$bin" --out-json "${bin%.bin}.json" >/dev/null 2> "${OUT}/logs/${name}_${output}_${route}.stderr.log"; done
 cmp "${OUT}/correctness/synthetic/${name}_${output}_c3.bin" "${OUT}/correctness/synthetic/${name}_${output}_direct.bin"; done; done
for output in 11 12 out0; do for route in c3 direct; do run_env "$route" timeout 300 taskset -c 0-7 "${OUT}/bin/ncnn_batch_output_stream_hc_cv56" \
 --param "${PARAM}" --bin "${MODEL_BIN}" --input-bin "${INPUTS}" --output "$output" --input-size 640 --threads 8 --packing 1 \
 2> "${OUT}/logs/fixed100_${output}_${route}.stderr.log" | sha256sum | cut -d' ' -f1 > "${OUT}/correctness/fixed100/${output}_${route}.sha256"; done
 cmp "${OUT}/correctness/fixed100/${output}_c3.sha256" "${OUT}/correctness/fixed100/${output}_direct.sha256"; done
printf 'c3_direct_byte_exact_seven_fills_and_fixed100_three_outputs\n' > "${OUT}/correctness/PASS.txt"

run_env direct HC_CV56_TRACE=1 timeout 120 taskset -c 0-7 "${OUT}/bin/ncnn_dump_output_hc_cv56" --param "${PARAM}" --bin "${MODEL_BIN}" \
 --input in0 --output out0 --input-size 640 --threads 8 --packing 1 --precision default --fill 0.01337 --out-bin "${OUT}/trace/direct.bin" \
 --out-json "${OUT}/trace/direct.json" >/dev/null 2> "${OUT}/trace/direct.stderr.log"
run_phase(){ route=$1; dest=$2; run_env "$route" HC_CV46_PHASE_TRACE=1 timeout 300 taskset -c 0-7 "${OUT}/bin/ncnn_infer_bench_hc_cv56" \
 --param "${PARAM}" --bin "${MODEL_BIN}" --input-size 640 --threads 8 --packing 1 --warmup 10 --runs 1 --input-bin "${INPUTS}" \
 > "$dest" 2> "${dest%.json}.stderr.log"; }
orders=('c3 direct' 'direct c3' 'c3 direct')
for i in 0 1 2; do block=$(printf 'block%02d' $((i+1))); mkdir -p "${OUT}/phase/${block}"; seq=0; for route in ${orders[$i]}; do seq=$((seq+1)); \
 run_phase "$route" "${OUT}/phase/${block}/seq${seq}_${route}.json"; sleep 1; done; sleep 2; done

decision=$(python3 "${STAGE}/analyze_hc_cv56_phase_r1.py" --out-dir "${OUT}" --experiment-id "${RUN_ID}")
printf '# HC56 direct packed-B phase oracle\n\nDecision: `%s`\n' "$decision" > "${OUT}/README.md"
{ printf 'experiment_id=%s\ndecision=%s\n' "$RUN_ID" "$decision"; printf 'source_header_sha256='; sha256sum "${SRC}/src/layer/arm/convolution_3x3_winograd_fp16s.h" | cut -d' ' -f1; \
 printf 'benchmark_sha256='; sha256sum "${OUT}/bin/ncnn_infer_bench_hc_cv56" | cut -d' ' -f1; printf 'created_at=%s\n' "$(date --iso-8601=seconds)"; } > "${OUT}/manifest.txt"
find "${OUT}" -type f ! -name sha256sum.txt ! -name "$(basename "$STATUS")" -print0 | sort -z | xargs -0 sha256sum > "${OUT}/sha256sum.txt"
printf '%s completed: %s\n' "$RUN_ID" "$decision"
[[ "$decision" = SELECT_HC56_DIRECT_PACK_FOR_NETWORK ]]
