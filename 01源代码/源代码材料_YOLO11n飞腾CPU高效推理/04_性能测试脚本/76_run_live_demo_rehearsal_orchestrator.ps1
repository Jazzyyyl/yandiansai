param(
    [string]$HostName = "127.0.0.1",
    [int]$Port = 0,
    [string]$User = "<linux_user>",
    [string]$RemoteProject = "/home/<linux_user>/phytium_vision_turbo",
    [switch]$RunShortGate,
    [int]$MaxFrames = 30,
    [switch]$DryRun,
    [switch]$Prompt,
    [int]$TimeoutMs = 600,
    [string]$LocalRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"

function Find-SshTunnelPort {
    param(
        [string]$TargetHost,
        [int]$ConnectTimeoutMs
    )

    $ports = @()
    try {
        $ports = Get-NetTCPConnection -State Listen -ErrorAction Stop |
            Where-Object {
                $_.LocalAddress -in @("127.0.0.1", "0.0.0.0", "::1", "::") -and
                $_.LocalPort -gt 0
            } |
            Select-Object -ExpandProperty LocalPort |
            Sort-Object -Unique
    } catch {
        $ports = @()
    }

    foreach ($candidatePort in $ports) {
        $client = [System.Net.Sockets.TcpClient]::new()
        try {
            $task = $client.ConnectAsync($TargetHost, $candidatePort)
            if (-not $task.Wait($ConnectTimeoutMs) -or -not $client.Connected) {
                continue
            }
            $stream = $client.GetStream()
            $stream.ReadTimeout = $ConnectTimeoutMs
            $buffer = New-Object byte[] 256
            $read = 0
            try {
                $read = $stream.Read($buffer, 0, $buffer.Length)
            } catch {
                $read = 0
            }
            if ($read -le 0) {
                continue
            }
            $banner = [System.Text.Encoding]::ASCII.GetString($buffer, 0, $read).Trim()
            if ($banner -like "SSH-*") {
                return [pscustomobject]@{
                    port = $candidatePort
                    banner = $banner
                }
            }
        } finally {
            $client.Close()
            $client.Dispose()
        }
    }

    return $null
}

function Write-OrchestratorReport {
    param(
        [string]$Status,
        [string]$ProbeStatus,
        [string]$Banner,
        [bool]$DryRunMode,
        [string]$Message
    )

    $outJson = Join-Path $LocalRoot "results\json\live_demo_rehearsal_orchestrator.json"
    $outMd = Join-Path $LocalRoot "docs\submission\25_live_demo_rehearsal_orchestrator.md"
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outJson) | Out-Null
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outMd) | Out-Null

    $payload = [ordered]@{
        generated_at = (Get-Date).ToString("s")
        status = $Status
        probe_status = $ProbeStatus
        host = $HostName
        port = "<redacted>"
        user = if ($User -eq "<linux_user>") { "<linux_user>" } else { "<provided>" }
        remote_project = if ($RemoteProject -like "/home/*/phytium_vision_turbo") { "/home/<linux_user>/phytium_vision_turbo" } else { "<provided>" }
        run_short_gate = [bool]$RunShortGate
        max_frames = $MaxFrames
        dry_run = $DryRunMode
        ssh_banner = $Banner
        message = $Message
        live_rehearsal_audit_required = $true
    }
    $payload | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $outJson

    $runMode = if ($DryRunMode) { "dry_run" } else { "execute" }
    $mdLines = @(
        "# Live Demo Rehearsal Orchestrator Report",
        "",
        ("Generated at: {0}" -f $payload.generated_at),
        "",
        "## 1. Summary",
        "",
        "| Item | Value |",
        "|---|---:|",
        ("| Status | {0} |" -f $Status),
        ("| Probe status | {0} |" -f $ProbeStatus),
        ("| Host | {0} |" -f $HostName),
        "| Port | <redacted> |",
        ("| Mode | {0} |" -f $runMode),
        ("| Run short gate | {0} |" -f ([bool]$RunShortGate)),
        ("| Max frames | {0} |" -f $MaxFrames),
        "",
        "## 2. Next Step",
        "",
        $Message,
        "",
        "This report does not contain passwords and does not store SSH credentials."
    )
    ($mdLines -join "`n") | Set-Content -Encoding UTF8 $outMd

    Write-Host "Wrote: $outJson"
    Write-Host "Wrote: $outMd"
}

Write-Host "== Live demo rehearsal orchestrator =="
Write-Host "This script does not store credentials. SSH/SCP will prompt interactively when needed."

if ($Prompt) {
    if ($User -eq "<linux_user>" -or [string]::IsNullOrWhiteSpace($User)) {
        $inputUser = Read-Host "Linux user"
        if (-not [string]::IsNullOrWhiteSpace($inputUser)) {
            $User = $inputUser.Trim()
        }
    }
    if ($RemoteProject -like "*<linux_user>*" -and $User -ne "<linux_user>" -and -not [string]::IsNullOrWhiteSpace($User)) {
        $RemoteProject = "/home/$User/phytium_vision_turbo"
    }
    $inputProject = Read-Host "Remote project path [default: $RemoteProject]"
    if (-not [string]::IsNullOrWhiteSpace($inputProject)) {
        $RemoteProject = $inputProject.Trim()
    }
}

$selected = $null
if ($Port -gt 0) {
    $selected = [pscustomobject]@{
        port = $Port
        banner = "manual_port"
    }
} else {
    Write-Host "No port provided. Probing local SSH-like tunnel..."
    $selected = Find-SshTunnelPort -TargetHost $HostName -ConnectTimeoutMs $TimeoutMs
}

if ($null -eq $selected) {
    $message = "No SSH-like local tunnel was found. Reopen Sunlogin SSH tunnel and rerun scripts/75 or this orchestrator."
    Write-OrchestratorReport -Status "not_ready" -ProbeStatus "not_found" -Banner "" -DryRunMode ([bool]$DryRun) -Message $message
    throw $message
}

Write-Host ("Selected SSH-like tunnel: {0}:{1} banner={2}" -f $HostName, $selected.port, $selected.banner)

$probeScript = Join-Path $PSScriptRoot "75_probe_sunlogin_ssh_tunnel.ps1"
if (Test-Path $probeScript) {
    & $probeScript -HostName $HostName -Ports @($selected.port) | Out-Host
}

if ($User -eq "<linux_user>" -or [string]::IsNullOrWhiteSpace($User)) {
    $message = "User was not provided. Rerun with -User <linux_user>."
    Write-OrchestratorReport -Status "not_ready" -ProbeStatus "pass" -Banner $selected.banner -DryRunMode ([bool]$DryRun) -Message $message
    throw $message
}

if ($RemoteProject -like "*<linux_user>*" -or [string]::IsNullOrWhiteSpace($RemoteProject)) {
    $message = "RemoteProject was not provided. Rerun with -RemoteProject /home/<linux_user>/phytium_vision_turbo."
    Write-OrchestratorReport -Status "not_ready" -ProbeStatus "pass" -Banner $selected.banner -DryRunMode ([bool]$DryRun) -Message $message
    throw $message
}

$runScript = Join-Path $PSScriptRoot "72_run_live_demo_rehearsal.ps1"
$fetchScript = Join-Path $PSScriptRoot "73_fetch_live_demo_rehearsal_results.ps1"

$runArgs = @(
    "-NoProfile", "-ExecutionPolicy", "Bypass",
    "-File", $runScript,
    "-HostName", $HostName,
    "-Port", $selected.port,
    "-User", $User,
    "-RemoteProject", $RemoteProject
)
if ($RunShortGate) {
    $runArgs += @("-RunShortGate", "-MaxFrames", $MaxFrames)
}
$fetchArgs = @(
    "-NoProfile", "-ExecutionPolicy", "Bypass",
    "-File", $fetchScript,
    "-HostName", $HostName,
    "-Port", $selected.port,
    "-User", $User,
    "-RemoteProject", $RemoteProject,
    "-LocalRoot", $LocalRoot
)

if ($DryRun) {
    Write-Host "Dry run only. Commands that would run:"
    Write-Host ("powershell " + ($runArgs -join " "))
    Write-Host ("powershell " + ($fetchArgs -join " "))
    Write-OrchestratorReport -Status "dry_run_ready" -ProbeStatus "pass" -Banner $selected.banner -DryRunMode $true -Message "Dry run passed. Rerun without -DryRun to execute rehearsal and fetch audit."
    exit 0
}

Write-Host "Starting remote rehearsal..."
& powershell @runArgs
if ($LASTEXITCODE -ne 0) {
    $message = "Remote rehearsal command failed. Check SSH prompt, credentials, and remote project path."
    Write-OrchestratorReport -Status "run_failed" -ProbeStatus "pass" -Banner $selected.banner -DryRunMode $false -Message $message
    exit $LASTEXITCODE
}

Write-Host "Fetching rehearsal results..."
& powershell @fetchArgs
if ($LASTEXITCODE -ne 0) {
    $message = "Fetch/audit command failed. Check remote summary path and SSH/SCP prompts."
    Write-OrchestratorReport -Status "fetch_failed" -ProbeStatus "pass" -Banner $selected.banner -DryRunMode $false -Message $message
    exit $LASTEXITCODE
}

Write-OrchestratorReport -Status "complete" -ProbeStatus "pass" -Banner $selected.banner -DryRunMode $false -Message "Rehearsal run and fetch completed. Check results/json/live_demo_rehearsal_audit.json."

