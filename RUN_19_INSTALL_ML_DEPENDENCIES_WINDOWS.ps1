param(
  [ValidateSet('cu126','cpu')][string]$Compute = 'cu126'
)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$python=Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Missing .venv. Run RUN_01_PREFLIGHT_FRESH_WINDOWS_CMD.cmd first.' }
Write-Host "Installing official PyTorch+Torchvision wheels: $Compute" -ForegroundColor Cyan
Write-Host 'Model checkpoint is NOT included in this step.'
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
& $python -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Compute"
if ($LASTEXITCODE -ne 0) { throw 'torch/torchvision install failed. Consult https://pytorch.org/get-started/locally/' }
& $python -m pip install numpy
if ($LASTEXITCODE -ne 0) { throw 'numpy install failed' }
& $python -c "import torch,torchvision,numpy; print('TORCH',torch.__version__); print('TORCHVISION',torchvision.__version__); print('CUDA_AVAILABLE',torch.cuda.is_available()); print('GPU',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU ONLY')"
if ($LASTEXITCODE -ne 0) { throw 'PyTorch runtime import/integrity check failed' }
& $python (Join-Path $root 'scripts\check_ml_environment.py')
if ($LASTEXITCODE -ne 0) { throw 'ML environment readiness audit failed' }
Write-Host 'ML_DEPENDENCIES: INSTALLED_AND_IMPORTED (pretrained inference not yet tested)' -ForegroundColor Green
