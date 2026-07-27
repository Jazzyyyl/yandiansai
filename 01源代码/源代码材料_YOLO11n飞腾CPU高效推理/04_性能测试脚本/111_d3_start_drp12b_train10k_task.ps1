param(
  [string]$Python = "C:\Users\pc\miniconda3\envs\py312\python.exe",
  [string]$Data = "datasets/coco2017/coco_train2017_10k.yaml",
  [string]$RunName = "d3_drp_regmax12_rp15_img576_train10k_e20ft50",
  [int]$DistillEpochs = 20,
  [int]$FinetuneEpochs = 50,
  [int]$MaxImages = 10000,
  [int]$Batch = 16,
  [int]$TopK = 256,
  [int]$Workers = 4,
  [string]$Device = "0",
  [string]$TaskName = "D3_DRP12B_Train10k",
  [string]$LogDir = "results/logs"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Runner = Join-Path $LogDir "$TaskName.runner.ps1"
$Log = Join-Path $LogDir "$TaskName.log"
$Status = Join-Path $LogDir "$TaskName.status.txt"
$Err = Join-Path $LogDir "$TaskName.err"

$runnerContent = @"
`$ErrorActionPreference = "Stop"
Set-Location "$Root"
`$env:PYTHONIOENCODING = "utf-8"
"started=`$(Get-Date -Format s)" | Set-Content -Path "$Status" -Encoding UTF8
try {
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "scripts\106_d3_gpu_distill_rpdfl_matrix.ps1" `
    -Python "$Python" `
    -Only D3-DRP12 `
    -Data "$Data" `
    -RunName "$RunName" `
    -DistillEpochs $DistillEpochs `
    -FinetuneEpochs $FinetuneEpochs `
    -MaxImages $MaxImages `
    -Batch $Batch `
    -TopK $TopK `
    -Workers $Workers `
    -Device "$Device" *> "$Log"
  `$code = `$LASTEXITCODE
  "exit=`$code finished=`$(Get-Date -Format s)" | Set-Content -Path "$Status" -Encoding UTF8
  exit `$code
} catch {
  `$message = `$_.Exception.ToString()
  `$message | Out-File -FilePath "$Err" -Encoding UTF8 -Append
  "exit=1 failed=`$(Get-Date -Format s)" | Set-Content -Path "$Status" -Encoding UTF8
  exit 1
}
"@

Set-Content -Path $Runner -Value $runnerContent -Encoding UTF8
Remove-Item -Path $Log, $Err -ErrorAction SilentlyContinue
"queued=$(Get-Date -Format s)" | Set-Content -Path $Status -Encoding UTF8

$RunnerPath = (Resolve-Path $Runner).Path
$Pwsh = Join-Path $env:WINDIR "System32\WindowsPowerShell\v1.0\powershell.exe"
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue | Out-Null
$Action = New-ScheduledTaskAction -Execute $Pwsh -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$RunnerPath`""
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(5)
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName

Write-Host "[D3] scheduled task: $TaskName"
Write-Host "[D3] runner: $Runner"
Write-Host "[D3] log: $Log"
Write-Host "[D3] status: $Status"

