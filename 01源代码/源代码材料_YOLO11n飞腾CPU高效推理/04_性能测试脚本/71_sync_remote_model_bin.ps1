param(
    [string]$HostName = "127.0.0.1",
    [Parameter(Mandatory = $true)]
    [int]$Port,
    [Parameter(Mandatory = $true)]
    [string]$User,
    [Parameter(Mandatory = $true)]
    [string]$RemoteProject,
    [string]$LocalRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [switch]$Repackage
)

$ErrorActionPreference = "Stop"

$Rel = "models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin"
$LocalRel = $Rel -replace "/", "\"
$LocalPath = Join-Path $LocalRoot $LocalRel
$RemotePath = "$RemoteProject/$Rel"

Write-Host "=== YOLO11n NCNN bin sync ==="
Write-Host "Remote: ${User}@${HostName}:${RemotePath}"
Write-Host "Local : $LocalPath"
Write-Host "Port  : $Port"
Write-Host ""
Write-Host "Note: this script does not store passwords. Enter the SSH password when scp prompts."

$test = Test-NetConnection -ComputerName $HostName -Port $Port -WarningAction SilentlyContinue
if (-not $test.TcpTestSucceeded) {
    throw "SSH tunnel is not reachable at ${HostName}:${Port}. Start the Sunlogin SSH tunnel or pass the correct -Port."
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $LocalPath) | Out-Null

scp -P $Port "${User}@${HostName}:$RemotePath" "$LocalPath"

if (-not (Test-Path $LocalPath)) {
    throw "Sync failed: local file was not created: $LocalPath"
}

$item = Get-Item $LocalPath
if ($item.Length -le 0) {
    throw "Sync failed: local file is empty: $LocalPath"
}

Write-Host "SYNC_OK $($item.FullName) bytes=$($item.Length)"

if ($Repackage) {
    $pack = Join-Path $LocalRoot "scripts\70_make_submission_source_package.ps1"
    powershell -NoProfile -ExecutionPolicy Bypass -File $pack
}

