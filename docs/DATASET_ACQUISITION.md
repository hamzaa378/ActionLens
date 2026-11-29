# Automated dataset acquisition - v0.2.0

## What is automated

`RUN_08_AUTO_DATASET_SETUP_FRESH_WINDOWS_CMD.cmd` detects compatible Python, creates a local `.venv` if missing, checks Git, clones verified official repositories when absent (preserves existing clones), generates an EPIC 5-video pilot manifest, inventories the FPVSum source, audits metadata, and writes structured status reports.

This does **not** download the EPIC original MP4s or FPVSum YouTube videos. File retrieval can be massive, can fail due to external host restrictions, and must respect media usage rights. Public dataset annotations are only one part of the full dataset.

## Commands (fresh PowerShell)

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_08_AUTO_DATASET_SETUP_FRESH_WINDOWS_CMD.cmd
& .\RUN_05_EPIC_VIDEO_DRYRUN_FRESH_WINDOWS_CMD.cmd
& .\RUN_09_LOCAL_VIDEO_INVENTORY_FRESH_WINDOWS_CMD.cmd
```

When the official downloader's split/checksum CSV files are present, you can explicitly opt in to selected original video retrieval:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_07_DOWNLOAD_EPIC_VIDEOS_FRESH_WINDOWS_CMD.cmd
```

Type `DOWNLOAD` at the confirmation prompt only after inspecting the dry run, disk space and rights. The helper requests **only one pilot video by default** (adjustable using `--max-videos` in direct Python invocation), not the entire EPIC corpus.

## Important: official EPIC downloader metadata

Official source: https://github.com/epic-kitchens/epic-kitchens-download-scripts

The repository documents the local CSV metadata defaults:
- `data/epic_55_splits.csv`
- `data/epic_100_splits.csv`
- `data/md5.csv`
- `data/errata.csv` (can also be required by some commands)

The official fork documents that the `data` folder is untracked; these CSVs may not be present after cloning. v0.2.0 **checks, reports and refuses to download** if the required split/checksum metadata is missing. `EPIC_100_validation.csv` is an annotation file, not a replacement for the official downloader's split/MD5 metadata. Obtain such resources only from official/authorized sources. The downloader may also suffer server 404/reset errors even with correct metadata.

## Video inspection and sources

Original MP4s from authorized sources go under `datasets/epic_kitchens/videos_download` or `datasets/custom_videos/development`. The scanner uses FFprobe when installed and saves results to `reports/local_video_inventory.json` and `.csv`.

FPVSum: https://github.com/azuxmioy/fpvsum . Its GitHub repository provides annotations, catalog and retrieval scripts. Only a subset of video sequences have ground-truth highlight annotations, and linked videos may not be consistently available. Do not bulk-download without verifying access and reuse rights.

## Evaluation split hygiene
The automatically chosen 5-video EPIC pilot is a small integration subset of public validation annotations. It is *not* the Samsung organizer's specified 138-video validation subset, and no challenge-test evaluation score should be reported from it. Keep training/development/test data separate and record every source commit.
