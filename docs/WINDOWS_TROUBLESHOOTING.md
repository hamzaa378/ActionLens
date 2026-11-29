# Windows fixes and exact PowerShell commands

## Python error from v0.1.0
The initial version required `py -3.11`. v0.2.0 works with installed Python 3.10-3.15 **for metadata and the standard-library video inventory**. The recommended target for deep-learning libraries remains Python 3.11, verified again before we install PyTorch.

From a **fresh PowerShell** terminal:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
py -0p
Get-Command py, python, git -ErrorAction SilentlyContinue
& .\RUN_08_AUTO_DATASET_SETUP_FRESH_WINDOWS_CMD.cmd
```

If the script still says no compatible Python is available, install Python 3.11 (user scope) with winget:

```powershell
winget install --id Python.Python.3.11 --exact --source winget --scope user --accept-package-agreements --accept-source-agreements
```

Close all PowerShell windows and open a fresh PowerShell. Re-run `RUN_08_AUTO_DATASET_SETUP_FRESH_WINDOWS_CMD.cmd` from the permanent project folder.

If Git is missing, use:

```powershell
winget install --id Git.Git --exact --source winget --scope user --accept-package-agreements --accept-source-agreements
```

Then start a fresh PowerShell. If winget does not work, install Python from https://www.python.org/downloads/windows/ and Git from https://git-scm.com/download/win manually, ensure the launcher/Git are on PATH, and start a fresh terminal.

## Broken `.venv`
If the existing `.venv` Python is broken, the automation deliberately DOES NOT overwrite it. You can rename it for backup first, after verifying you do not need its installed packages:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
Rename-Item -LiteralPath ".\.venv" -NewName (".venv_backup_" + (Get-Date -Format 'yyyyMMdd_HHmmss'))
& .\RUN_08_AUTO_DATASET_SETUP_FRESH_WINDOWS_CMD.cmd
```

Do **not** delete `datasets`, `tools`, `weights`, `outputs`, `_state`, or `_update_backups`.

## Dataset acquisition failures
Read `reports/dataset_setup_clone_metadata.log` and `_state/acquisition_status.json`. Git clone may fail because of connectivity, access restrictions, DNS or a partially created folder. The script never deletes an existing clone. Only manually remove a clearly incomplete, newly created clone after confirming it contains no user data.

## EPIC media download blockers
The official downloader reads local `data/epic_55_splits.csv`, `data/epic_100_splits.csv`, `data/md5.csv`. If these official files are absent, the opt-in video script stops before downloading. Ask the dataset maintainers / review the official README for a legitimate source, or use an independently licensed local video to continue pipeline development. Do not generate fake checksums.

## FFprobe
FFprobe is not needed to clone annotations. Install FFmpeg when working with original videos; confirm with `ffprobe -version` from a fresh terminal.
