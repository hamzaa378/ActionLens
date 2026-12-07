param([string[]]$PlanJobs=@(),[string[]]$ExportJobs=@(),[string[]]$ObjectJobs=@())
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$stage=Join-Path (Join-Path $env:USERPROFILE 'Downloads') "ActionLens_V046_Evidence_$stamp"
New-Item -ItemType Directory -Path $stage | Out-Null
function Copy-Evidence([string]$source,[string]$dest) {
    if (!(Test-Path -LiteralPath $source -PathType Container)) { throw "Missing evidence folder: $source" }
    New-Item -ItemType Directory -Path $dest -Force | Out-Null
    Get-ChildItem -LiteralPath $source -File | Where-Object { $_.Extension -in '.json','.txt','.csv' -and $_.Length -lt 25MB } | Copy-Item -Destination $dest
}
$reports=Join-Path $root 'reports\v460'
if (Test-Path -LiteralPath $reports) { Copy-Evidence $reports (Join-Path $stage 'reports') }
foreach ($kind in @('plans','exports','objects')) {
    $jobs = switch ($kind) { 'plans' {$PlanJobs}; 'exports' {$ExportJobs}; 'objects' {$ObjectJobs} }
    foreach ($job in $jobs) {
        if ($job -notmatch '^[A-Za-z0-9_-]{1,48}$') {throw 'Invalid job ID'}
        Copy-Evidence (Join-Path $root "outputs\v460_$kind\$job") (Join-Path $stage "$kind\$job")
    }
}
$all=Get-ChildItem -LiteralPath $stage -Recurse -File
if (!$all) {throw 'No evidence files collected'}
$lines=foreach ($f in $all) { (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()+'  '+$f.FullName.Substring($stage.Length+1).Replace('\','/') }
$lines | Set-Content -LiteralPath (Join-Path $stage 'COLLECTION_SHA256SUMS.txt') -Encoding UTF8
$zip="$stage.zip"
Compress-Archive -Path "$stage\*" -DestinationPath $zip
Get-Item -LiteralPath $zip
Get-FileHash -LiteralPath $zip -Algorithm SHA256
Write-Host 'V046 EVIDENCE COLLECTION PASS' -ForegroundColor Green
