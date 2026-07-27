#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

ACL_SRC="${ACL_SRC:-/home/thtf/opt/phytium_accel/src/ComputeLibrary}"
ACL_BUILD_DIR="${ACL_BUILD_DIR:-build/acl-neon}"
LOG="$ROOT/results/logs/build_acl_neon_$(run_id).log"

if [ ! -d "$ACL_SRC" ]; then
  echo "missing ACL source: $ACL_SRC" >&2
  exit 2
fi

cd "$ACL_SRC"
log_cmd "build/check ACL NEON CPU library"
{
  echo "=== ACL NEON build ==="
  date
  uname -a
  command -v scons || true
  scons --version | head -3 || true
  echo "ACL_SRC=$ACL_SRC"
  echo "ACL_BUILD_DIR=$ACL_BUILD_DIR"

  # Compute Library may still return non-zero while optional graph/examples targets are late in the build.
  # We accept the build only if the core CPU libraries exist after this command.
  set +e
  scons -j"$(nproc)" \
    Werror=0 debug=0 asserts=0 \
    neon=1 opencl=0 openmp=1 cppthreads=1 \
    arch=arm64-v8.2-a os=linux build=native examples=0 gemm_tuner=0 \
    build_dir="$ACL_BUILD_DIR"
  SCONS_RC=$?
  set -e
  echo "SCONS_RC=$SCONS_RC"

  LIBDIR="$ACL_SRC/build/$ACL_BUILD_DIR"
  if [ ! -f "$LIBDIR/libarm_compute.so" ]; then
    # ACL SCons prepends build/ to a relative build_dir on some versions.
    LIBDIR="$ACL_SRC/build/build/acl-neon"
  fi
  echo "ACL_LIBDIR=$LIBDIR"
  find "$LIBDIR" -maxdepth 1 \( -name 'libarm_compute*.so' -o -name 'libarm_compute*.a' \) -printf '%p %s\n' | sort || true
  test -f "$LIBDIR/libarm_compute.so"
  test -f "$LIBDIR/libarm_compute_core.so"
} 2>&1 | tee "$LOG"

echo "acl build log: $LOG"

