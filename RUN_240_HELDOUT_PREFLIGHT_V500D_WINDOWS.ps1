$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Existing Python missing; no automatic environment changes' }
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$stamp = Get-Date -Format yyyyMMdd_HHmmss_fff
$dest = Join-Path $PSScriptRoot "reports\v500d\inventory_$stamp"
$script = Join-Path $PSScriptRoot 'scripts\research_v500d.py'
& $python $script inventory --output $dest
if ($LASTEXITCODE -ne 0) { throw 'V500D inventory failed; inspect preceding error' }
$zip = Join-Path (Split-Path -Parent $PSScriptRoot) "ActionLens_V050D_Preflight_Evidence_$stamp.zip"
& $python $script bundle --folder $dest --output $zip
if ($LASTEXITCODE -ne 0) { throw 'V500D evidence collection failed' }
$inventory = Join-Path $dest 'inventory.json'
$report = Get-Content -LiteralPath $inventory -Raw | ConvertFrom-Json
Get-FileHash -LiteralPath $inventory -Algorithm SHA256
Get-FileHash -LiteralPath $zip -Algorithm SHA256
Write-Host "V500D PREFLIGHT COMPLETE status=$($report.status) selected=$(@($report.selected).Count) evidence=$zip" -ForegroundColor Green
Write-Host "INVENTORY: $inventory"
Write-Host 'No new inference, scoring, downloads or rendering started. Review the selected participants before authorizing freeze/inference.'
