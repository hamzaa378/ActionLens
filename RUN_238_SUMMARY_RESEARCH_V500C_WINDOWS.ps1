param([string]$FrozenPath = '')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Existing main Python missing; no automatic environment changes' }
$stamp = Get-Date -Format yyyyMMdd_HHmmss_fff
$dest = Join-Path $PSScriptRoot "reports\v500c\summary_$stamp"
$timer = [System.Diagnostics.Stopwatch]::StartNew()
$a = @('run','--output',$dest)
if ($FrozenPath) { $a += @('--frozen',$FrozenPath) }
& $python (Join-Path $PSScriptRoot 'scripts\research_v500c.py') @a
if ($LASTEXITCODE -ne 0) { throw "V500C research blocked; inspect preceding error. Do not regenerate neural caches. Output: $dest" }
$timer.Stop()
$names = @('frozen_plans.json','score.json')
$manifest = $names | ForEach-Object { $h = (Get-FileHash -LiteralPath (Join-Path $dest $_) -Algorithm SHA256).Hash.ToLowerInvariant(); "$h  $_" }
$manifest | Set-Content -LiteralPath (Join-Path $dest 'SHA256SUMS.txt') -Encoding ASCII
$zip = Join-Path (Split-Path -Parent $PSScriptRoot) "ActionLens_V050C_Summary_Evidence_$stamp.zip"
Compress-Archive -Path "$dest\frozen_plans.json","$dest\score.json","$dest\SHA256SUMS.txt" -DestinationPath $zip
Get-FileHash -LiteralPath $zip -Algorithm SHA256
Write-Host "V500C SUMMARY RESEARCH COMPLETE elapsed=$($timer.Elapsed) evidence=$zip" -ForegroundColor Green
$review = Join-Path $dest 'review_P30_101'
& $python (Join-Path $PSScriptRoot 'scripts\research_v500c.py') review --plan (Join-Path $dest 'frozen_plans.json') --video P30_101 --output $review
if ($LASTEXITCODE -ne 0) { Write-Warning 'Optional blind review pack could not be generated; scored evidence ZIP is already complete.' }
else { Write-Host "OPTIONAL BLIND REVIEW: $review\review.html" }
