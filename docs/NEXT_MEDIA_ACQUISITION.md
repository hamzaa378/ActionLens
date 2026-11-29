# Next media acquisition (safe and explicit)

Confirmed on user's Windows machine on 2026-11-18 for v0.2.0:
- Metadata acquisition succeeded; EPIC annotations commit `ea8b40457a400c3fffa1c7f406ef3dc169cc2522`.
- FPVSum repository commit `9af31f9027ef2b3f5f34a39bf17df5b120a9cc25`.
- EPIC downloader commit `4f11fb2b579833f360c3c7bb917bf1e24a9787b5`.
- EPIC pilot manifest has 5 IDs: `P01_11,P01_12,P01_13,P01_14,P01_15`.
- `RUN_05` dry run selected **P01_11** and found all required official split/checksum metadata FILES present (content not validated).
- NO video files were present yet. FFmpeg/FFprobe missing at previous checkpoint.

## 1. Install FFmpeg (not Python)
From any PowerShell terminal with `winget`:
```powershell
winget install --id Gyan.FFmpeg --exact --source winget --accept-package-agreements --accept-source-agreements
```
Then open a NEW terminal and run `ffmpeg -version` and `ffprobe -version`.
Official download page: https://ffmpeg.org/download.html

## 2. Run the synthetic video test before real media
`RUN_13_VERIFY_VIDEO_PIPELINE_FRESH_WINDOWS_CMD.cmd` creates a synthetic 30-second video if needed and verifies preview/export. This requires no network and NO real dataset.

## 3. Choose real pilot video
`RUN_05_EPIC_VIDEO_DRYRUN_FRESH_WINDOWS_CMD.cmd` will select P01_11 with the default max-one-video rule. The verified downloader command is reported verbatim by the dry-run script.

## 4. Explicitly approve one original download
`RUN_07_DOWNLOAD_EPIC_VIDEOS_FRESH_WINDOWS_CMD.cmd` asks the user to type `DOWNLOAD` before requesting a potentially large video. This runs the upstream downloader and cannot guarantee video-host availability, speed, original asset authenticity, or successful checksum validation. Do not start without sufficient free disk space, source permissions and a stable network connection.

## 5. Audit and preview
Run `RUN_09_LOCAL_VIDEO_INVENTORY_FRESH_WINDOWS_CMD.cmd`, inspect the `reports/local_video_inventory.json` for the actual location, and then `RUN_12_PREVIEW_VIDEO_BASELINE_FRESH_WINDOWS_CMD.cmd "<full-video-path>"`.

FPVSum public repository provides annotations/catalog and pointers; videos may be externally hosted and unavailable. No FPVSum video download automation or rights bypass included in this release.
