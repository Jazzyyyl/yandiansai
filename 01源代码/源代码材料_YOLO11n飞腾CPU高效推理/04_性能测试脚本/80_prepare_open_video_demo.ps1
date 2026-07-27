param(
    [string]$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$OutDir = "videos\input\open_source"
)

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path $Root).Path
$OutDirAbs = Join-Path $Root $OutDir
New-Item -ItemType Directory -Force -Path $OutDirAbs | Out-Null

$Api = "https://commons.wikimedia.org/w/api.php?action=query&titles=File:Hanoi_traffic.ogv&prop=imageinfo&iiprop=url%7Cextmetadata&format=json"
$MetaJson = Join-Path $OutDirAbs "hanoi_traffic_wikimedia_api.json"
$Video = Join-Path $OutDirAbs "hanoi_traffic.ogv"
$ProvenanceMd = Join-Path $OutDirAbs "hanoi_traffic_provenance.md"

Invoke-WebRequest -Uri $Api -OutFile $MetaJson -UseBasicParsing
$Meta = Get-Content $MetaJson -Raw | ConvertFrom-Json
$Page = $Meta.query.pages.PSObject.Properties.Value | Select-Object -First 1
$Info = $Page.imageinfo[0]
$Ext = $Info.extmetadata
$Url = $Info.url

if (-not (Test-Path $Video)) {
    Invoke-WebRequest -Uri $Url -OutFile $Video -UseBasicParsing
}

$Artist = ($Ext.Artist.value -replace "<[^>]+>", "")
$Credit = ($Ext.Credit.value -replace "<[^>]+>", "")
$License = $Ext.LicenseShortName.value
$LicenseUrl = $Ext.LicenseUrl.value
$DescUrl = $Info.descriptionurl

$Lines = @(
    "# Open Video Provenance: Hanoi traffic",
    "",
    "- File: videos/input/open_source/hanoi_traffic.ogv",
    "- Source page: $DescUrl",
    "- Direct URL: $Url",
    "- Author: $Artist",
    "- Credit: $Credit",
    "- License: $License",
    "- License URL: $LicenseUrl",
    "- Use in this project: baseline-vs-optimized CPU-only YOLO11n demo comparison.",
    "",
    "Attribution text for video overlay:",
    "",
    'Video: "Hanoi traffic" by Nick Nguyen, CC BY-SA 2.0, Wikimedia Commons'
)
Set-Content -Encoding UTF8 -Path $ProvenanceMd -Value $Lines

Write-Output "OPEN_VIDEO_READY video=$Video"
Write-Output "PROVENANCE=$ProvenanceMd"

