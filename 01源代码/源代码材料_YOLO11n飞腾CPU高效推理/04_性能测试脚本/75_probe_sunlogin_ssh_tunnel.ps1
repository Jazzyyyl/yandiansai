param(
    [string]$HostName = "127.0.0.1",
    [int[]]$Ports = @(),
    [switch]$ScanRange,
    [int]$StartPort = 20000,
    [int]$EndPort = 60000,
    [int]$TimeoutMs = 600,
    [switch]$IncludePortInReport,
    [string]$UserPlaceholder = "<linux_user>",
    [string]$RemoteProjectPlaceholder = "/home/<linux_user>/phytium_vision_turbo",
    [string]$LocalRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"

function Get-CandidatePorts {
    if ($Ports.Count -gt 0) {
        return $Ports | Sort-Object -Unique
    }

    $fromListeners = @()
    try {
        $fromListeners = Get-NetTCPConnection -State Listen -ErrorAction Stop |
            Where-Object {
                $_.LocalAddress -in @("127.0.0.1", "0.0.0.0", "::1", "::") -and
                $_.LocalPort -ge 1
            } |
            Select-Object -ExpandProperty LocalPort
    } catch {
        $fromListeners = @()
    }

    if ($ScanRange) {
        $rangePorts = $StartPort..$EndPort
        return @($fromListeners + $rangePorts) | Sort-Object -Unique
    }

    return $fromListeners | Sort-Object -Unique
}

function Test-SshBanner {
    param([int]$Port)

    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $task = $client.ConnectAsync($HostName, $Port)
        if (-not $task.Wait($TimeoutMs)) {
            return [pscustomobject]@{
                port = $Port
                reachable = $false
                ssh_banner = $false
                banner = ""
                error = "connect_timeout"
            }
        }

        if (-not $client.Connected) {
            return [pscustomobject]@{
                port = $Port
                reachable = $false
                ssh_banner = $false
                banner = ""
                error = "not_connected"
            }
        }

        $stream = $client.GetStream()
        $stream.ReadTimeout = $TimeoutMs
        $buffer = New-Object byte[] 256
        $read = 0
        try {
            $read = $stream.Read($buffer, 0, $buffer.Length)
        } catch {
            $read = 0
        }

        $banner = ""
        if ($read -gt 0) {
            $banner = [System.Text.Encoding]::ASCII.GetString($buffer, 0, $read).Trim()
        }
        $isSsh = $banner -like "SSH-*"

        return [pscustomobject]@{
            port = $Port
            reachable = $true
            ssh_banner = $isSsh
            banner = $banner
            error = ""
        }
    } catch {
        return [pscustomobject]@{
            port = $Port
            reachable = $false
            ssh_banner = $false
            banner = ""
            error = $_.Exception.Message
        }
    } finally {
        $client.Close()
        $client.Dispose()
    }
}

Write-Host "== Sunlogin SSH tunnel probe =="
Write-Host "Host: $HostName"
Write-Host "This script does not store credentials. It only probes local TCP banners."

$candidatePorts = @(Get-CandidatePorts)
if ($candidatePorts.Count -eq 0) {
    Write-Host "No local listening ports found. If the tunnel is open, rerun with -ScanRange or -Ports <port>."
}

$results = New-Object System.Collections.Generic.List[object]
foreach ($port in $candidatePorts) {
    $result = Test-SshBanner -Port $port
    if ($result.reachable -or $result.ssh_banner) {
        $results.Add($result) | Out-Null
    }
}

$sshCandidates = @($results | Where-Object { $_.ssh_banner } | Sort-Object port)
$status = if ($sshCandidates.Count -gt 0) { "pass" } else { "not_found" }

Write-Host ""
Write-Host "Probe status: $status"
if ($sshCandidates.Count -gt 0) {
    Write-Host "SSH-like tunnel candidates:"
    foreach ($candidate in $sshCandidates) {
        Write-Host ("  port={0} banner={1}" -f $candidate.port, $candidate.banner)
    }

    $firstPort = $sshCandidates[0].port
    Write-Host ""
    Write-Host "Next commands with the first candidate:"
    Write-Host ("powershell -NoProfile -ExecutionPolicy Bypass -File scripts\72_run_live_demo_rehearsal.ps1 -HostName {0} -Port {1} -User {2} -RemoteProject {3}" -f $HostName, $firstPort, $UserPlaceholder, $RemoteProjectPlaceholder)
    Write-Host ("powershell -NoProfile -ExecutionPolicy Bypass -File scripts\73_fetch_live_demo_rehearsal_results.ps1 -HostName {0} -Port {1} -User {2} -RemoteProject {3}" -f $HostName, $firstPort, $UserPlaceholder, $RemoteProjectPlaceholder)
} else {
    Write-Host "No SSH banner found on current local listening ports."
    Write-Host "If Sunlogin remote control works but SSH fails, reopen the Sunlogin SSH tunnel and rerun this probe."
}

$outJson = Join-Path $LocalRoot "results\json\sunlogin_ssh_tunnel_probe.json"
$outMd = Join-Path $LocalRoot "docs\submission\24_sunlogin_ssh_tunnel_probe_report.md"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outJson) | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outMd) | Out-Null

$payload = [ordered]@{
    generated_at = (Get-Date).ToString("s")
    host = $HostName
    status = $status
    candidate_count = $candidatePorts.Count
    reachable_count = @($results | Where-Object { $_.reachable }).Count
    ssh_candidate_count = $sshCandidates.Count
    ssh_candidates = @($sshCandidates | ForEach-Object {
        [ordered]@{
            port = if ($IncludePortInReport) { $_.port } else { "<redacted>" }
            banner = $_.banner
        }
    })
    note = "No credentials are stored. Actual ports are printed to console only unless -IncludePortInReport is used."
}
$payload | ConvertTo-Json -Depth 6 | Set-Content -Encoding UTF8 $outJson

$candidateRows = if ($sshCandidates.Count -gt 0) {
    ($sshCandidates | ForEach-Object {
        $reportPort = if ($IncludePortInReport) { $_.port } else { "<redacted>" }
        "| {0} | `{1}` |" -f $reportPort, $_.banner
    }) -join "`n"
} else {
    "| - | SSH banner not found |"
}

$mdLines = @(
    '# Sunlogin SSH Tunnel Probe Report',
    '',
    ('Generated at: {0}' -f $payload.generated_at),
    '',
    '## 1. Summary',
    '',
    '| Item | Value |',
    '|---|---:|',
    ('| Probe host | {0} |' -f $HostName),
    ('| Probe status | {0} |' -f $status),
    ('| Candidate port count | {0} |' -f $payload.candidate_count),
    ('| Reachable port count | {0} |' -f $payload.reachable_count),
    ('| SSH candidate count | {0} |' -f $payload.ssh_candidate_count),
    '',
    '## 2. SSH Candidates',
    '',
    '| Port | Banner |',
    '|---:|---|',
    $candidateRows,
    '',
    '## 3. Usage',
    '',
    'If an SSH candidate port is found, run:',
    '',
    '```powershell',
    ('powershell -NoProfile -ExecutionPolicy Bypass -File scripts\72_run_live_demo_rehearsal.ps1 -HostName {0} -Port <detected_port> -User <linux_user> -RemoteProject /home/<linux_user>/phytium_vision_turbo' -f $HostName),
    '```',
    '',
    'After rehearsal, fetch and audit results:',
    '',
    '```powershell',
    ('powershell -NoProfile -ExecutionPolicy Bypass -File scripts\73_fetch_live_demo_rehearsal_results.ps1 -HostName {0} -Port <detected_port> -User <linux_user> -RemoteProject /home/<linux_user>/phytium_vision_turbo' -f $HostName),
    '```',
    '',
    'This report does not contain passwords and does not store SSH credentials.'
)
$md = $mdLines -join "`n"
$md | Set-Content -Encoding UTF8 $outMd

Write-Host ""
Write-Host "Wrote: $outJson"
Write-Host "Wrote: $outMd"

