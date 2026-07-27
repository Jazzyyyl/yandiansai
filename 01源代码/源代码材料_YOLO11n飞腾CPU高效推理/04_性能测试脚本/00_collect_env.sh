#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
OUT="$ROOT/results/env"
mkdir -p "$OUT"

date '+%F %T %z' > "$OUT/date.txt"
whoami > "$OUT/whoami.txt" 2>&1 || true
hostname > "$OUT/hostname.txt" 2>&1 || true
uname -a > "$OUT/uname.txt" 2>&1 || true
lscpu > "$OUT/lscpu.txt" 2>&1 || true
lscpu -e > "$OUT/lscpu_e.txt" 2>&1 || true
cat /proc/cpuinfo > "$OUT/cpuinfo.txt" 2>&1 || true
free -h > "$OUT/free_h.txt" 2>&1 || true
df -hT > "$OUT/df_hT.txt" 2>&1 || true
lsblk -o NAME,MODEL,SIZE,TYPE,FSTYPE,MOUNTPOINT > "$OUT/lsblk.txt" 2>&1 || true
cat /etc/os-release > "$OUT/os_release.txt" 2>&1 || true
lsmod > "$OUT/lsmod.txt" 2>&1 || true

{
  echo "## Tool Versions"
  for c in python python3 pip pip3 gcc g++ make cmake ninja pkg-config git curl wget tar unzip xz perf taskset; do
    if command -v "$c" >/dev/null 2>&1; then
      echo "### $c"
      command -v "$c"
      "$c" --version 2>&1 | head -n 3 || true
    else
      echo "### $c"
      echo "missing"
    fi
  done
} > "$OUT/tool_versions.md"

if [ -x "$PYTHON_BIN" ]; then
  "$PYTHON_BIN" - <<'PY' > "$OUT/python_env.json"
import importlib, json, platform
mods = {}
for name in ["torch", "torchvision", "ultralytics", "numpy", "cv2", "PIL", "onnx", "onnxruntime", "psutil"]:
    try:
        mod = importlib.import_module("PIL" if name == "PIL" else name)
        mods[name] = getattr(mod, "__version__", "unknown")
    except Exception as exc:
        mods[name] = "missing:" + type(exc).__name__
print(json.dumps({"python": platform.python_version(), "packages": mods}, ensure_ascii=False, indent=2))
PY
  "$PYTHON_BIN" -m pip freeze | sort > "$OUT/pip_freeze.txt" 2>&1 || true
fi

echo "Environment snapshot written to $OUT"

