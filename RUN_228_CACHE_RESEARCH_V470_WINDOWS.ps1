$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$script = Join-Path $PSScriptRoot 'scripts\research_v470.py'
$video = Join-Path $PSScriptRoot 'datasets\epic_kitchens\videos_download\EPIC-KITCHENS\P30\videos\P30_101.MP4'
$objects = Join-Path $PSScriptRoot 'outputs\v460_objects\P30_owl_dense\report.json'
$expected = 'efdd995f9e6df73348248c58e2707af84fb5805622ac883ebdf11f28c677860e'
foreach ($p in @($python,$script,$video,$objects)) { if (!(Test-Path -LiteralPath $p -PathType Leaf)) { throw "Missing existing asset: $p" } }
if ((Get-FileHash -LiteralPath $objects -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'Object evidence differs from audited v460 report' }
$stamp = Get-Date -Format yyyyMMdd_HHmmss_fff
$dest = Join-Path $PSScriptRoot "reports\v470\cache_$stamp"
New-Item -ItemType Directory -Path $dest | Out-Null
$frozen = Join-Path $dest 'frozen.json'
$score = Join-Path $dest 'score.json'
$timer = [System.Diagnostics.Stopwatch]::StartNew()
$a = @('--mode','freeze','--video',$video,'--job','P30_v460_guarded','--owl-job','P30_101_v440_20261201_151633','--objects',$objects,'--expected-sha',$expected,'--output',$frozen)
& $python $script @a
if ($LASTEXITCODE -ne 0) { throw 'V470 freeze failed; do not repeat neural inference' }
$sha = (Get-FileHash -LiteralPath $frozen -Algorithm SHA256).Hash.ToLowerInvariant()
$a = @('--mode','score','--spec',$frozen,'--expected-sha',$sha,'--output',$score)
& $python $script @a
if ($LASTEXITCODE -ne 0) { throw "V470 score failed; frozen predictions preserved at $frozen" }
$timer.Stop()
$manifest = @('frozen.json','score.json') | ForEach-Object { $h = (Get-FileHash -LiteralPath (Join-Path $dest $_) -Algorithm SHA256).Hash.ToLowerInvariant(); "$h  $_" }
$manifest | Set-Content -LiteralPath (Join-Path $dest 'SHA256SUMS.txt') -Encoding ASCII
$zip = Join-Path (Split-Path -Parent $PSScriptRoot) "ActionLens_V047_Cache_Evidence_$stamp.zip"
Compress-Archive -Path "$dest\*" -DestinationPath $zip
Get-FileHash -LiteralPath $zip -Algorithm SHA256
Write-Host "V470 CACHE RESEARCH COMPLETE elapsed=$($timer.Elapsed) evidence=$zip" -ForegroundColor Green
