param(
    [string]$HostName = "127.0.0.1",
    [Parameter(Mandatory = $true)]
    [int]$Port,
    [Parameter(Mandatory = $true)]
    [string]$User,
    [Parameter(Mandatory = $true)]
    [string]$RemoteProject,
    [switch]$RunShortGate,
    [int]$MaxFrames = 30
)

$ErrorActionPreference = "Stop"

Write-Host "== Live demo rehearsal launcher =="
Write-Host "Target: $User@$HostName`:$Port"
Write-Host "Remote project: $RemoteProject"
Write-Host "This script does not store login credentials. SSH will ask interactively if needed."

$test = Test-NetConnection -ComputerName $HostName -Port $Port -InformationLevel Quiet -WarningAction SilentlyContinue
if (-not $test) {
    throw "SSH tunnel is not reachable: $HostName`:$Port"
}

$remoteGate = if ($RunShortGate) { "1" } else { "0" }
$remoteCmd = @"
cd '$RemoteProject' && chmod +x scripts/214_live_demo_rehearsal.sh && PROJECT='$RemoteProject' RUN_SHORT_GATE='$remoteGate' MAX_FRAMES='$MaxFrames' bash scripts/214_live_demo_rehearsal.sh
"@

Write-Host "Tunnel reachable. Starting remote rehearsal..."
ssh -o StrictHostKeyChecking=no -p $Port "$User@$HostName" $remoteCmd

