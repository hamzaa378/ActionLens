$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$script = Join-Path $PSScriptRoot 'scripts\research_v490.py'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Existing main Python missing; no automatic environment changes' }
$stamp = Get-Date -Format yyyyMMdd_HHmmss_fff
$dest = Join-Path $PSScriptRoot "reports\v490\nested_$stamp"
$timer = [System.Diagnostics.Stopwatch]::StartNew()
$a = @('--output',$dest)
& $python $script @a
if ($LASTEXITCODE -ne 0) { throw "V490 research blocked; inspect preceding error. Do not rerun neural inference. Output: $dest" }
$timer.Stop()
$manifest = @('frozen.json','score.json') | ForEach-Object { $h = (Get-FileHash -LiteralPath (Join-Path $dest $_) -Algorithm SHA256).Hash.ToLowerInvariant(); "$h  $_" }
$manifest | Set-Content -LiteralPath (Join-Path $dest 'SHA256SUMS.txt') -Encoding ASCII
$zip = Join-Path (Split-Path -Parent $PSScriptRoot) "ActionLens_V049_Advanced_Evidence_$stamp.zip"
Compress-Archive -Path "$dest\*" -DestinationPath $zip
Get-FileHash -LiteralPath $zip -Algorithm SHA256
Write-Host "V490 LEARNED RESEARCH COMPLETE elapsed=$($timer.Elapsed) evidence=$zip" -ForegroundColor Green
