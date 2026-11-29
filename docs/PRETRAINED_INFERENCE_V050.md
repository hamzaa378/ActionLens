# ActionLens v0.5.0: Real pretrained video inference (generic Kinetics-400)

## Scope and honest status
This release implements real 3D-CNN video classification using official torchvision **R3D-18** pretrained on **Kinetics-400**. It is a real pretrained model, *not* an EPIC-KITCHENS-100 trained verb/noun classifier. **Do not use its labels to fill the challenge `actions` array, calculate EPIC mAP, or claim compliance.** The v0.3 video summarization and v0.4 GT audit remain intact. We will add an EPIC-trained adapter later.

## Model and provenance
- Model `torchvision.models.video.r3d_18`, weights `R3D_18_Weights.KINETICS400_V1`.
- Official provenance URL `https://download.pytorch.org/models/r3d_18-b3b3357e.pth`; ~127 MB.
- The v0.5 package contains **zero trained weights**. Explicit opt-in required for download.
- Local checkpoint under `weights/torchhub/hub/checkpoints/` in permanent folder; SHA-256 digest must begin with the upstream filename's `b3b3357e` prefix. Existing mismatched files are refused *before* loading.
- Each temporal window is decoded from the original video with FFmpeg into 16 RGB frames; weight-defined transforms normalize and permute as documented by torchvision.
- Runs GPU if torch CUDA available or CPU otherwise.
- All windows are sampled without reading EPIC labels; `P01_11` GT remains held out for validation, not injected into predictions.

## Windows steps: one-time ML environment and model download
From a **fresh PowerShell window** after installing the ZIP into the permanent folder:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"

# Explicitly install official PyTorch GPU wheels (large download).
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\RUN_19_INSTALL_ML_DEPENDENCIES_WINDOWS.ps1 -Compute cu126
if ($LASTEXITCODE -ne 0) { throw 'ML installation failed' }

& .\RUN_19_VERIFY_ML_READINESS_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'ML readiness check failed' }

# Prompted, opt-in model-weight download from official PyTorch URL.
& .\RUN_20_PREPARE_R3D18_CHECKPOINT_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Model checkpoint preparation failed' }

# Real inference on only FIRST EIGHT WINDOWS of the downloaded P01_11 video.
& .\RUN_21_PRETRAINED_8_WINDOWS_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Pretrained inference failed' }
```

Use `-Compute cpu` in the installer for a CPU-only machine, or consult https://pytorch.org/get-started/locally/ for another supported CUDA version. Do not install both CPU and GPU wheel indexes indiscriminately. If your machine already has torch and torchvision, you may skip the installer after import verification.

On success, find model predictions and their generic label-space annotation in `outputs/v050_pretrained/P01_11_r3d18_kinetics_predictions.json`. For the complete 561.536-second video (281 windows at 4-second duration and 2-second stride), opt in separately:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_22_PRETRAINED_FULL_VIDEO_FRESH_WINDOWS_CMD.cmd
```

The full run can be substantially slower; don't request it before the eight-window pilot is verified. For alternate videos, the command supports `--video <absolute-path>` and output customization. For command help use:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\.venv\Scripts\python.exe .\scripts\run_pretrained_model.py --help
```

## New files and output contract
- `src/actionlens/pretrained_video.py`: window generation, FFmpeg RGB clip sampling, verified model loading, actual GPU/CPU inference, aggregation of generic temporal labels.
- `scripts/run_pretrained_model.py`: model evaluation CLI; `--max-windows 0` explicitly requests all windows.
- `scripts/prepare_r3d18_checkpoint.py`: real checkpoint loading/download and checkpoint provenance report.
- `scripts/check_ml_environment.py`: nonmutating dependency and CUDA audit.
- `reports/v050/ml_environment.json`: optional installation inspection, *not* successful inference.
- `reports/v050/r3d18_checkpoint_status.json`: checksum and weight-load status.
- `outputs/v050_pretrained/*_r3d18_kinetics_predictions.json`: actual top-5 scores for every processed window, timing, device and generic consecutive merged intervals.
- `RUN_23_VERIFY_PRETRAINED_INFERENCE_FOUNDATION_FRESH_WINDOWS_CMD.cmd`: offline source tests and runtime audit; **not** a pretrained inference acceptance gate.

## Checks and limitations
- Source ZIP and package tests do not require CUDA, pretrained weights or network access.
- First actual model acceptance requires Windows `RUN_20` checkpoint PASS **and** `RUN_21` inference PASS. Report this distinctly from tests.
- Kinetics-400 labels do not map one-to-one to 97 EPIC verbs and 300 EPIC nouns; EPIC-100 action mAP cannot be computed from these generic labels.
- Pilot processes eight overlapping windows near the start of the input; it is not full-video coverage.
- Sliding-window classification is not boundary-refined temporal action detection; preliminary generic segments are for inspection only.
- Runtime speed and memory must be measured on the user's machine, not guessed.

## References
- https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.r3d_18.html
- https://pytorch.org/get-started/locally/
- EPIC-compatible follow-up candidate: https://github.com/epic-kitchens/C1-Action-Recognition-TSN-TRN-TSM
