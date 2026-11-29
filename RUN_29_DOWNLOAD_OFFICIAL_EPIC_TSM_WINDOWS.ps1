param([switch]$ConfirmDownload)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$root=$PSScriptRoot
$dest=Join-Path $root 'weights\epic100\tsm_rgb.ckpt'
$partial=$dest+'.part'
$url='https://www.dropbox.com/s/5yxnzubch7b6niu/tsm_rgb.ckpt?dl=1'
if (-not $ConfirmDownload) { throw 'Requires explicit -ConfirmDownload; no network action performed.' }
if (Test-Path -LiteralPath $dest -PathType Leaf) {
    Write-Host 'CHECKPOINT_EXISTS: will not overwrite existing file.'
} else {
    if (!(Get-Command curl.exe -ErrorAction SilentlyContinue)) { throw 'curl.exe missing' }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dest) | Out-Null
    Write-Host 'Downloading official research checkpoint from the EPIC model GitHub README URL.'
    Write-Host 'Large transfer; if interrupted, .part stays protected for resume. The archive will NOT be deserialized.'
    & curl.exe --fail --location --retry 4 --retry-delay 5 --connect-timeout 30 --continue-at - --output $partial $url
    if ($LASTEXITCODE -ne 0) { throw 'Official checkpoint download failed. Partial file preserved for resume; no installed checkpoint.' }
    $file=Get-Item -LiteralPath $partial
    if ($file.Length -lt 1MB) { throw 'Downloaded data too small for a model checkpoint; refusing promotion.' }
    $stream=[System.IO.File]::OpenRead($partial)
    try {
        $header=New-Object byte[] 4
        $count=$stream.Read($header,0,4)
        if ($count -ne 4) { throw 'Checkpoint is too short' }
    } finally { $stream.Dispose() }
    $isZip=($header[0] -eq 80 -and $header[1] -eq 75 -and $header[2] -eq 3 -and $header[3] -eq 4)
    $isPickle=($header[0] -eq 128)
    if (-not ($isZip -or $isPickle)) { throw 'Downloaded content does not resemble a model checkpoint. Refusing promotion.' }
    $python=Join-Path $root '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) { throw 'Existing ActionLens virtual environment is missing' }
    & $python 'scripts\check_epic_tsm_assets_v070.py' --inspect-file $partial
    if ($LASTEXITCODE -ne 0) { throw 'Downloaded checkpoint failed non-executing ZIP integrity check; retained .part for investigation.' }
    Move-Item -LiteralPath $partial -Destination $dest
}
$python=Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Existing ActionLens virtual environment is missing' }
& $python 'scripts\prepare_epic_official_v060.py'
if ($LASTEXITCODE -ne 0) { throw 'Checkpoint inspection failed' }
& $python 'scripts\check_epic_tsm_assets_v070.py'
if ($LASTEXITCODE -ne 0) { throw 'v0.7 passive checkpoint gate failed' }
Write-Host 'EPIC_TSM_DOWNLOAD: ARCHIVE_INSPECTED_ONLY; authenticity, compatibility and inference NOT verified.'
