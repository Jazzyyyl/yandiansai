param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path "results/json", "results/raw_csv", "results/logs", "docs/report" | Out-Null

$ProbePy = Join-Path $env:TEMP "d3_gpu_env_probe.py"
@'
import json, platform, shutil, subprocess, sys
from pathlib import Path
info = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
}
try:
    import torch
    info["torch"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()
    info["torch_cuda"] = torch.version.cuda
    info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
except Exception as exc:
    info["torch_error"] = repr(exc)
try:
    import ultralytics
    info["ultralytics"] = ultralytics.__version__
except Exception as exc:
    info["ultralytics_error"] = repr(exc)
Path("results/json/d3_gpu_env_probe.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(info, ensure_ascii=False, indent=2))
'@ | Set-Content -Encoding UTF8 $ProbePy

& $Python $ProbePy
Remove-Item -Force $ProbePy

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | Out-File -Encoding utf8 "results/logs/d3_gpu_nvidia_smi.txt"
Write-Host "Wrote results/json/d3_gpu_env_probe.json"

