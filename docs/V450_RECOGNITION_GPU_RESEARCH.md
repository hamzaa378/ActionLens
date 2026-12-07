# v0.45 — sequence recognition, research reliability and GPU compatibility

The v0.44 production pipeline and all six summary policies are unchanged. New experiments are additive. No model, encoder, decoder or recognition policy is automatically promoted.

## Windows driver and environment

The observed NVIDIA 591.86 driver advertises CUDA 13.1 compatibility but exposes NVENC API 13.0. FFmpeg 9.0.2 requires NVENC API 13.1, which requires driver 610 or newer (NVIDIA Video Codec SDK 13.1 readme: https://docs.nvidia.com/video-technologies/video-codec-sdk/13.1/read-me/index.html). NVIDIA's 610.88 Studio driver listing supports the RTX 4060 Laptop GPU: https://www.nvidia.com/en-gb/geforce/drivers/details/274488/. Use the NVIDIA/OEM driver installer for your exact laptop and Windows version; reboot. No CUDA Toolkit reinstall is needed for this issue. Preserve PyTorch's working cu126 runtime. Driver compatibility must be established with a real preflight after reboot.

From the installed ActionLens folder, dot-source `SETUP_V450_GPU_ENV_WINDOWS.ps1` to run CUDA compute and an actual 30-frame NVENC preflight. No environment variables are modified unless a path is explicitly passed. Optional `-CudaToolkitRoot` requires an existing `bin/nvcc.exe`; optional `-FFmpegBin` requires both FFmpeg and FFprobe. These prepend paths in the current session only. `-PersistUser` explicitly updates user-scope PATH and CUDA_PATH after backing up those values to `_state/v450_env_backup_*.json`. It never modifies machine-scope variables; a machine PATH entry may still take precedence in a fresh session, so prefer the dot-sourced session. `-RestoreUser -BackupFile <backup>` restores the prior user values. Never point CUDA_PATH at a nonexistent folder. Toolkit installation, driver installation and reboot are user operations, not performed by this release.

## Research commands (PowerShell, installed project folder)

```
$python = '.\.venv\Scripts\python.exe'
$video = Join-Path (Get-Location).Path 'datasets\epic_kitchens\videos_download\EPIC-KITCHENS\P30\videos\P30_101.MP4'
$job = 'P30_101_v440_20261201_151633'
$stamp = Get-Date -Format yyyyMMdd_HHmmss
& $python .\scripts\research_v450.py --mode decode-probe --video $video --output ".\reports\v450\phase_$stamp.json"
& .\RUN_222_BENCHMARK_V450_FRESH_WINDOWS_CMD.cmd
& $python .\scripts\research_v450.py --mode sequence-probe --video $video --job $job --output ".\reports\v450\sequence_$stamp.json"
```

The benchmark freezes dependencies, inputs and the experiment plan, validates cache/media fingerprints, and commits each completed video into `reports/v450/checkpoints/<plan_sha>/<video_id>/`. Rerun the same command to reuse valid per-video checkpoints. This is integrity-checked resume, not independent numerical recomputation; if the manifest or inputs differ, it fails rather than silently accepting the result. The new sequence model uses top-five candidates, original probability ratio >= 0.8, log-score emissions, a fixed transition penalty, and optional bounded object evidence. It is evaluated separately with and without existing object boxes. The six previous summary plans remain unchanged; Pareto analysis considers predicted and annotation-based metrics separately. It does not tune against the same evaluation annotations or deploy a new summary policy. Temporal event mAP remains internal, not official challenge mAP.

## Optional OWLv2 model study

Provisioning is explicit, approximately 620 MB, revision `7c77fc1316a353da3109f81d80ae118dd58fd55b`. The pinned safetensors SHA-256 is independently published at https://huggingface.co/google/owlv2-base-patch16-ensemble/blob/7c77fc1316a353da3109f81d80ae118dd58fd55b/model.safetensors. No pickle weights are downloaded. The source-bound PNG frame pack uses existing detector sample times and verifies all image hashes. Actual model execution requires a compatible local Transformers/Pillow/PyTorch environment; check imports before inference, and do not upgrade the existing TSM environment blindly. The v0.44 local inference adapter is used and its results are bound to a source and frozen plan. A sequence ablation accepts the resulting file only with an explicit expected SHA-256. Sparse OWLv2 samples cannot establish whole-video object recall or contact accuracy.

```
$bundle = '.\weights\v450_owlv2_pinned'
$pack = ".\reports\v450\owl_frames_$stamp"
$objects = ".\reports\v450\owl_objects_$stamp.json"
& $python .\scripts\research_v450.py --mode owl-provision --bundle $bundle --authorize-download
& $python .\scripts\research_v450.py --mode owl-frames --video $video --job $job --output $pack --samples 12
& $python .\scripts\research_v450.py --mode owl-infer --bundle $bundle --pack $pack --output $objects --device cuda
$sha=(Get-FileHash -LiteralPath $objects -Algorithm SHA256).Hash.ToLowerInvariant()
& $python .\scripts\research_v450.py --mode sequence-probe --video $video --job $job --objects $objects --expected-sha $sha --output ".\reports\v450\owl_sequence_$stamp.json"
```

The model and real Windows CUDA inference were not executed in the build environment. Upstream egocentric contact-model execution is not integrated in v0.45; the v0.44 validated import interface remains. No model accuracy claim is made.

## Encoding and human ratings

`--mode encoding-study --video ... --job ...` runs a tiny NVENC preflight BEFORE any expensive encode. An unavailable hardware encoder records a skipped report in `outputs/v450_encoding_studies/<job>` and leaves the normal libx264 encoder unchanged. Use a different job after a skipped study if you want to rerun it; never overwrite reports. The successful experimental candidate still uses the v0.44 quality comparison and is not a production artifact.

`--mode ratings-aggregate --ratings <collected_v440_receipts> --output <new_json>` aggregates paired ratings versus reference, rejects duplicate reviewer/plan combinations, and reports descriptive results only. The old frozen local evaluation adapters remain available. Real independent validation, human ratings, upstream contact-model execution, full real-video phase equality, fresh-video timing and Windows cumulative acceptance are pending.
