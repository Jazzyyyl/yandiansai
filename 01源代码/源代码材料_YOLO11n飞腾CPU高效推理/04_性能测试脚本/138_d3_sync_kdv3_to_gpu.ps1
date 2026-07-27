param(
  [string]$HostName = "192.168.137.9",
  [int]$Port = 22,
  [string]$User = "pc",
  [string]$Password = "",
  [string]$RemoteRoot = "G:/phytium_d3",
  [string]$RemotePython = "C:/Users/pc/miniconda3/envs/py312/python.exe",
  [switch]$Verify
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

if ($Password.Trim().Length -eq 0) {
  $secure = Read-Host "GPU SSH password" -AsSecureString
  $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
  try {
    $Password = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
  } finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
  }
}

$files = @(
  "src/common/d3_dfl_distill_utils.py",
  "src/training/d3_distill_rpdfl.py",
  "src/training/d3_regmax_train.py",
  "src/training/d3_distill_rpdfl_v2.py",
  "src/training/d3_distill_rpdfl_v3.py",
  "src/analysis/d3_coco_error_diagnosis.py",
  "src/analysis/d3_gpu_candidate_val.py",
  "src/analysis/d3_kdv3_final_gate.py",
  "src/analysis/d3_per_level_regmax_probe.py",
  "src/export_ncnn/export_d3_decodeaware.py",
  "src/export_ncnn/export_d3_per_level.py",
  "src/training/d3_per_level_regmax_distill.py",
  "src/training/d3_per_level_strong_recovery.py",
  "src/training/d3_gpu_candidate_finetune.py",
  "src/data/d3_prepare_coco_train_full.py",
  "scripts/132_d3_gpu_kdv3_matchbox.ps1",
  "scripts/133_d3_gpu_kdv3_strong_matrix.ps1",
  "scripts/134_d3_gpu_kdv3_staged_freeze.ps1",
  "scripts/135_d3_gpu_kdv3_final_gate.ps1",
  "scripts/136_d3_gpu_kdv3_export_deploy_artifacts.ps1",
  "scripts/137_d3_kdv3_phytium_deploy_gate.sh",
  "scripts/139_d3_gpu_kdv3_lowdisturb_recovery.ps1",
  "scripts/140_d3_gpu_structure_recovery.ps1",
  "scripts/141_d3_gpu_structure_calibration.ps1",
  "scripts/142_d3_gpu_per_level_export.ps1",
  "scripts/148_d3_gpu_r7_strong_recovery.ps1",
  "docs/plan/D3_KDV3_NEXT_OPTIMIZATION_PLAN.md",
  "docs/plan/D3_KDV3_NEXT_ROUND_STRONG_EXPERIMENT_PLAN.md",
  "docs/report/d3_kdv3_execution_progress.md",
  "docs/report/d3_kdv3_strong_experiment_results.md"
)

$env:KD_GPU_HOST = $HostName
$env:KD_GPU_PORT = [string]$Port
$env:KD_GPU_USER = $User
$env:KD_GPU_PASSWORD = $Password
$env:KD_GPU_REMOTE_ROOT = $RemoteRoot
$env:KD_GPU_REMOTE_PYTHON = $RemotePython
$env:KD_GPU_VERIFY = if ($Verify) { "1" } else { "0" }
$env:KD_GPU_FILES_JSON = ($files | ConvertTo-Json -Compress)

@'
import json
import os
import posixpath
from pathlib import Path

import paramiko

host = os.environ["KD_GPU_HOST"]
port = int(os.environ["KD_GPU_PORT"])
user = os.environ["KD_GPU_USER"]
password = os.environ["KD_GPU_PASSWORD"]
remote_root = os.environ["KD_GPU_REMOTE_ROOT"].replace("\\", "/").rstrip("/")
remote_python = os.environ["KD_GPU_REMOTE_PYTHON"].replace("\\", "/")
verify = os.environ.get("KD_GPU_VERIFY") == "1"
files = json.loads(os.environ["KD_GPU_FILES_JSON"])
local_root = Path.cwd()

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(
    hostname=host,
    port=port,
    username=user,
    password=password,
    timeout=12,
    banner_timeout=12,
    auth_timeout=12,
    allow_agent=False,
    look_for_keys=False,
)
sftp = client.open_sftp()

def parent_dir(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""

def mkdir_p(path: str) -> None:
    if not path or path in {".", "/", "\\"}:
        return
    try:
        sftp.stat(path)
        return
    except FileNotFoundError:
        parent = parent_dir(path.rstrip("/"))
        if parent and parent != path:
            mkdir_p(parent)
        try:
            sftp.mkdir(path)
        except OSError:
            pass

uploaded = []
missing = []
for rel in files:
    local_path = local_root / rel
    if not local_path.exists():
        missing.append(rel)
        continue
    remote_path = posixpath.join(remote_root, rel.replace("\\", "/"))
    mkdir_p(parent_dir(remote_path))
    sftp.put(str(local_path), remote_path)
    uploaded.append(rel)

print("UPLOADED")
for rel in uploaded:
    print(rel)
if missing:
    print("MISSING_LOCAL")
    for rel in missing:
        print(rel)

if verify:
    command = (
        'powershell -NoProfile -ExecutionPolicy Bypass -Command '
        f'"cd {remote_root}; '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/132_d3_gpu_kdv3_matchbox.ps1)); '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/133_d3_gpu_kdv3_strong_matrix.ps1)); '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/134_d3_gpu_kdv3_staged_freeze.ps1)); '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/135_d3_gpu_kdv3_final_gate.ps1)); '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/136_d3_gpu_kdv3_export_deploy_artifacts.ps1)); '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/139_d3_gpu_kdv3_lowdisturb_recovery.ps1)); '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/140_d3_gpu_structure_recovery.ps1)); '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/141_d3_gpu_structure_calibration.ps1)); '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/142_d3_gpu_per_level_export.ps1)); '
        '$null = [scriptblock]::Create((Get-Content -Raw scripts/148_d3_gpu_r7_strong_recovery.ps1)); '
        f'& {remote_python} -m compileall src/training/d3_distill_rpdfl_v3.py src/training/d3_per_level_regmax_distill.py src/training/d3_per_level_strong_recovery.py src/training/d3_gpu_candidate_finetune.py src/data/d3_prepare_coco_train_full.py src/analysis/d3_coco_error_diagnosis.py src/analysis/d3_kdv3_final_gate.py src/analysis/d3_per_level_regmax_probe.py src/export_ncnn/export_d3_decodeaware.py src/export_ncnn/export_d3_per_level.py"'
    )
    stdin, stdout, stderr = client.exec_command(command, timeout=180)
    rc = stdout.channel.recv_exit_status()
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    print(f"VERIFY_RC={rc}")
    if out.strip():
        print("VERIFY_STDOUT_START")
        print(out)
        print("VERIFY_STDOUT_END")
    if err.strip():
        print("VERIFY_STDERR_START")
        print(err)
        print("VERIFY_STDERR_END")
    if rc != 0:
        raise SystemExit(rc)

client.close()
'@ | py -3 -

Remove-Item Env:\KD_GPU_PASSWORD -ErrorAction SilentlyContinue
Write-Host "[D3-KDv3-GPU-Sync] complete"

