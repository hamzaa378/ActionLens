# ActionLens v0.3.0 video ingestion + preview baseline

## What this release DOES
- Reads a user-provided local MP4/MOV/MKV (source never modified).
- Uses FFprobe to validate source metadata and FFmpeg to decode sampled grayscale frames.
- Retains sampled frame presentation times from FFmpeg `showinfo` (resampled at configured FPS).
- Extracts simple motion and visual-novelty signals from frame differences.
- Builds overlapping temporal candidates, greedily chooses non-overlapping highlights inside 15% budget.
- Encodes a NEW H.264/AAC highlight MP4, preserves audio if an audio track is present.
- Writes a deliberately **non-compliant baseline JSON** with `label: UNCLASSIFIED_BASELINE` and `actions: []`, plus diagnostics.
- Tests synthetic smoke media end-to-end (including audio), selection/budget logic and metadata.

## What this release does NOT do
- No action recognition, verb-noun localization, semantic object interactions or learned highlight importance.
- No EPIC/FPVSum model training or evaluation. A working summary is not evidence of action-aware performance.
- No challenge-ready supported label predictions. `UNCLASSIFIED_BASELINE` is intentionally not a challenge category.
- No original video acquisition by default: official downloads remain opt-in and may be large.
- No GUI, GPU requirement or third-party Python packages.

## Supported platform
- Windows: Python 3.10-3.15 standard library (validated for user on Python 3.12 with previous v0.2.0; v0.3.0 Windows run needs verification). Requires FFmpeg + FFprobe on PATH for new video stages.
- Linux: baseline core tested in container on FFmpeg 7.x, Python 3.x.
- Output uses libx264, default settings CRF 24 and AAC 128k when source contains audio. Requires a FFmpeg build with libx264 available.

## Windows fresh PowerShell instructions (from permanent folder)
```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_11_GENERATE_SYNTHETIC_VIDEO_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "Synthetic smoke video failed" }
& .\RUN_12_PREVIEW_VIDEO_BASELINE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "Video preview failed" }
& .\RUN_13_VERIFY_VIDEO_PIPELINE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "Video pipeline regression gate failed" }
```

Preview your actual EPIC video by supplying an explicit path as argument:
```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_09_LOCAL_VIDEO_INVENTORY_FRESH_WINDOWS_CMD.cmd
& .\RUN_12_PREVIEW_VIDEO_BASELINE_FRESH_WINDOWS_CMD.cmd "C:\full\path\to\video.MP4"
```
Or run directly:
```powershell
& .\.venv\Scripts\python.exe .\scripts\preview_summary.py "C:\full\path\to\video.MP4" --ratio 0.15
```

Outputs: `outputs/v030_baseline/<video_stem>_baseline_highlights.mp4`, `<video_stem>_baseline.json`, `<video_stem>_baseline_diagnostics.json`.

## Important limitations
- The filter-generated sample timestamps follow FFmpeg's resampling schedule; they are mapped to timeline seconds, but the original video may use variable frame rate. Do not claim individual action start/end precision from this baseline.
- `FFprobe` success and an encoded preview are NOT full corruption checks of entire datasets.
- For clips with delayed or discontinuous audio, the simple trim/concat audio path may fail or produce discontinuities. Failures do not overwrite the original video.
- The 15% cap applies to the sum of requested source clip intervals. Encoded output duration can vary slightly because of frame/audio boundaries. JSON reports the selected source interval budget; do not treat encoded duration as exact to a millisecond.
- Existing output filenames can be regenerated/overwritten by `RUN_12`. Never place originals in `outputs/v030_baseline` using matching names.
- The synthetic video uses FFmpeg `testsrc2`, and MUST NOT be used for action model training or accuracy claims.

## Future milestones
v0.4: stable data adapters and accurate action-model checkpoint compatibility spike; EPIC vocabulary and dataset split checks. v0.5: temporal verb-noun action inference. v0.6: action-aware ranking and benchmark evaluations.
