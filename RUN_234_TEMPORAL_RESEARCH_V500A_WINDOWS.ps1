$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Existing main Python missing; no automatic environment changes' }
$stamp = Get-Date -Format yyyyMMdd_HHmmss_fff
$dest = Join-Path $PSScriptRoot "reports\v500a\nested_$stamp"
$timer = [System.Diagnostics.Stopwatch]::StartNew()
$a = @('--output',$dest)
& $python (Join-Path $PSScriptRoot 'scripts\research_v500a.py') @a
if ($LASTEXITCODE -ne 0) { throw "V500A research blocked; inspect preceding error. Do not regenerate neural caches. Output: $dest" }
$timer.Stop()
$names = @('frozen.json','score.json','P21_01_model.npz','P22_103_model.npz','P24_07_model.npz','P28_111_model.npz','P30_101_model.npz')
$manifest = $names | ForEach-Object { $h = (Get-FileHash -LiteralPath (Join-Path $dest $_) -Algorithm SHA256).Hash.ToLowerInvariant(); "$h  $_" }
$manifest | Set-Content -LiteralPath (Join-Path $dest 'SHA256SUMS.txt') -Encoding ASCII
$zip = Join-Path (Split-Path -Parent $PSScriptRoot) "ActionLens_V050A_Temporal_Evidence_$stamp.zip"
Compress-Archive -Path "$dest\*" -DestinationPath $zip
Get-FileHash -LiteralPath $zip -Algorithm SHA256
Write-Host "V500A TEMPORAL RESEARCH COMPLETE elapsed=$($timer.Elapsed) evidence=$zip" -ForegroundColor Green
