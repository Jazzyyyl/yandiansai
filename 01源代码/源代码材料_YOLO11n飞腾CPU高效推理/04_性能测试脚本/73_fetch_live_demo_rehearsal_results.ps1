param(
    [string]$HostName = "127.0.0.1",
    [Parameter(Mandatory = $true)]
    [int]$Port,
    [Parameter(Mandatory = $true)]
    [string]$User,
    [Parameter(Mandatory = $true)]
    [string]$RemoteProject,
    [string]$LocalRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"

Write-Host "== Fetch live demo rehearsal results =="
Write-Host "Target: $User@$HostName`:$Port"
Write-Host "This script does not store credentials. SSH/SCP may ask interactively."

$test = Test-NetConnection -ComputerName $HostName -Port $Port -InformationLevel Quiet -WarningAction SilentlyContinue
if (-not $test) {
    throw "SSH tunnel is not reachable: $HostName`:$Port"
}

$localSummary = Join-Path $LocalRoot "results\json\live_demo_rehearsal_summary.json"
$localLogDir = Join-Path $LocalRoot "results\logs"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $localSummary) | Out-Null
New-Item -ItemType Directory -Force -Path $localLogDir | Out-Null

$remoteSummary = "$RemoteProject/results/json/live_demo_rehearsal_summary.json"
scp -P $Port "${User}@${HostName}:$remoteSummary" "$localSummary"

$remoteLog = ssh -p $Port "$User@$HostName" "cd '$RemoteProject' && ls -t results/logs/live_demo_rehearsal_*.log 2>/dev/null | head -1"
$remoteLog = ($remoteLog | Select-Object -First 1).Trim()
$localLog = ""
if ($remoteLog) {
    $localLog = Join-Path $localLogDir (Split-Path -Leaf $remoteLog)
    scp -P $Port "${User}@${HostName}:$RemoteProject/$remoteLog" "$localLog"
}

$py = Join-Path $LocalRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    $py = "python"
}

$auditArgs = @(
    "src\analysis\live_demo_rehearsal_audit.py",
    "--summary", "results\json\live_demo_rehearsal_summary.json"
)
if ($localLog) {
    $auditArgs += @("--log", $localLog)
}
& $py @auditArgs

