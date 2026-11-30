param([switch]$AuthorizeDownload)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not $AuthorizeDownload) { throw 'Explicit -AuthorizeDownload required for packages and two public model files.' }
if (Test-Path '.\reports\v370\plan.json') { throw 'Frozen experiment exists. Do not modify detector environment.' }
$main = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $main)) { throw 'Main environment missing.' }
& $main -c "import sys; assert sys.version_info[:2]==(3,12)"
if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 required.' }
$venv = Join-Path $PSScriptRoot 'tools\v370_detector_env'
$python = Join-Path $venv 'Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    & $main -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Detector environment creation failed.' }
}
& $python -m pip install --disable-pip-version-check --only-binary=:all: 'mediapipe==0.10.21' 'numpy==1.26.4' 'opencv-contrib-python==4.11.0.86'
if ($LASTEXITCODE -ne 0) { throw 'Detector dependency installation failed.' }
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
$weights = Join-Path $PSScriptRoot 'weights\v370'
New-Item -ItemType Directory -Force -Path $weights | Out-Null
$models = @(
    @{ name='hand_landmarker.task'; url='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' },
    @{ name='efficientdet_lite0.tflite'; url='https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite' }
)
foreach ($m in $models) {
    $dest = Join-Path $weights $m.name
    if (!(Test-Path -LiteralPath $dest)) {
        $part = "$dest.part"
        if (Test-Path -LiteralPath $part) { throw "Partial download exists: $part; inspect and remove manually before retry." }
        Invoke-WebRequest -UseBasicParsing -Uri $m.url -OutFile $part
        Move-Item -LiteralPath $part -Destination $dest
    }
    Get-FileHash -Algorithm SHA256 -LiteralPath $dest
}
& $python -c "import mediapipe as m; import numpy as n; assert m.__version__=='0.10.21'; from pathlib import Path; p=Path('weights/v370'); v=m.tasks.vision; b=m.tasks.BaseOptions; h=v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(base_options=b(model_asset_path=str(p/'hand_landmarker.task')))); image=m.Image(image_format=m.ImageFormat.SRGB,data=n.zeros((360,640,3),dtype=n.uint8)); h.detect(image); h.close(); o=v.ObjectDetector.create_from_options(v.ObjectDetectorOptions(base_options=b(model_asset_path=str(p/'efficientdet_lite0.tflite')))); o.detect(image); o.close(); print('V370_DETECTOR_MODELS_LOAD_AND_SMOKE_PASS')"
if ($LASTEXITCODE -ne 0) { throw 'Model initialization failed.' }
Write-Host 'V370_DETECTOR_SETUP PASS' -ForegroundColor Green
