[CmdletBinding()]
param([string]$CudaToolkitRoot, [string]$FFmpegBin, [switch]$PersistUser, [switch]$RestoreUser, [string]$BackupFile)
$ErrorActionPreference='Stop'
$project=$PSScriptRoot
$state=Join-Path $project '_state'
New-Item -ItemType Directory -Force -Path $state | Out-Null
if ($RestoreUser) {
    if (!$BackupFile -or !(Test-Path -LiteralPath $BackupFile -PathType Leaf)) { throw 'Specify the environment backup JSON.' }
    $b=Get-Content -LiteralPath $BackupFile -Raw | ConvertFrom-Json
    foreach ($name in @('CUDA_PATH','Path')) { [Environment]::SetEnvironmentVariable($name,$b.$name,'User') }
    Write-Host 'User environment restored. Open a new terminal.'; return
}
$prepend=@()
if ($CudaToolkitRoot) {
    $CudaToolkitRoot=(Resolve-Path -LiteralPath $CudaToolkitRoot).Path
    $nvcc=Join-Path $CudaToolkitRoot 'bin\nvcc.exe'
    if (!(Test-Path -LiteralPath $nvcc -PathType Leaf)) { throw 'CUDA Toolkit not installed at specified path (nvcc.exe missing).' }
    if ($CudaToolkitRoot -match ';') { throw 'Invalid toolkit path.' }
    $prepend+= (Join-Path $CudaToolkitRoot 'bin')
}
if ($FFmpegBin) {
    $FFmpegBin=(Resolve-Path -LiteralPath $FFmpegBin).Path
    foreach ($n in @('ffmpeg.exe','ffprobe.exe')) { if (!(Test-Path -LiteralPath (Join-Path $FFmpegBin $n) -PathType Leaf)) { throw "Missing $n" } }
    if ($FFmpegBin -match ';') { throw 'Invalid FFmpeg path.' }
    $prepend=@($FFmpegBin)+$prepend
}
function Add-First([string]$old,[string[]]$dirs) {
    $rest=@($old -split ';' | Where-Object { $_ -and ($_ -notin $dirs) })
    return ((@($dirs)+$rest) -join ';')
}
if ($PersistUser) {
    if (!$prepend.Count) { throw 'No environment changes specified.' }
    $backup=Join-Path $state ('v450_env_backup_'+[guid]::NewGuid().ToString('N')+'.json')
    $oldPath=[Environment]::GetEnvironmentVariable('Path','User')
    $oldCuda=[Environment]::GetEnvironmentVariable('CUDA_PATH','User')
    @{Path=$oldPath;CUDA_PATH=$oldCuda} | ConvertTo-Json | Set-Content -LiteralPath $backup -Encoding UTF8
    if ($CudaToolkitRoot) { [Environment]::SetEnvironmentVariable('CUDA_PATH',$CudaToolkitRoot,'User') }
    [Environment]::SetEnvironmentVariable('Path',(Add-First $oldPath $prepend),'User')
    Write-Host "User environment backup: $backup"
}
if ($CudaToolkitRoot) { $env:CUDA_PATH=$CudaToolkitRoot }
if ($prepend.Count) { $env:Path=Add-First $env:Path $prepend }
# No global CUDA or driver changes. Dot-source to keep process-only settings in caller.
Write-Host "CUDA_PATH=$env:CUDA_PATH"
Get-Command ffmpeg.exe,ffprobe.exe -ErrorAction Stop | Select-Object Name,Source
if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) { & nvidia-smi.exe --query-gpu=name,driver_version,memory.total --format=csv }
$python=Join-Path $project '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Existing ActionLens virtual environment missing.' }
& $python -c "import torch; print('torch',torch.__version__,'runtime',torch.version.cuda,'CUDA available',torch.cuda.is_available()); assert torch.cuda.is_available(); x=torch.arange(8,device='cuda'); assert x.sum().item()==28; torch.cuda.synchronize(); print('CUDA COMPUTE SMOKE PASS')"
if ($LASTEXITCODE -ne 0) { throw 'CUDA compute smoke failed; do not alter the existing venv blindly.' }
$report=Join-Path $project ('reports\v450\gpu_preflight_'+(Get-Date -Format yyyyMMdd_HHmmss)+'.json')
& $python (Join-Path $project 'scripts\research_v450.py') --mode preflight --output $report
if ($LASTEXITCODE -ne 0) { throw 'Encoder preflight execution failed.' }
Write-Host "GPU preflight receipt: $report"
