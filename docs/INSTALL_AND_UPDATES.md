# Stable-folder ZIP installation and updates

## Initial install
1. Download `ActionLens_v0.1.0_Dataset_Foundation.zip` into Downloads.
2. Open a **fresh** Windows PowerShell window.
3. Run the commands below as-is. They will install into `%USERPROFILE%\Downloads\ActionLens`, without deleting existing datasets.

```powershell
Set-Location "$env:USERPROFILE\Downloads"
Expand-Archive -LiteralPath '.\ActionLens_v0.1.0_Dataset_Foundation.zip' -DestinationPath '.\ActionLens_Release_v0.1.0' -Force
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\ActionLens_Release_v0.1.0\INSTALL_OR_UPDATE_WINDOWS.ps1' -Destination "$env:USERPROFILE\Downloads\ActionLens"
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
cmd.exe /c RUN_01_PREFLIGHT_FRESH_WINDOWS_CMD.cmd
```

## Future updates
For a later `ActionLens_v0.2.0_*.zip` package, extract it into a **different temporary release folder** and run the `INSTALL_OR_UPDATE_WINDOWS.ps1` from that release, specifying the **same destination** `...\Downloads\ActionLens`. Do not manually delete or rename the permanent project folder.

The installer uses the signed-off release manifest (SHA256 integrity list, not a cryptographic signature) and performs the following:
1. Check source files match the manifest hashes.
2. Reject any managed file path under protected local-data directories.
3. Back up existing managed files that will change in `_update_backups/<release>_<timestamp>_<id>/`.
4. Overwrite only the managed source/config/doc/test files included in the new release.
5. Keep all files not mentioned by the release, including every local dataset and checkpoint.
6. Add a JSONL installation receipt to `_state/update_history.jsonl`.

**Limits:** This is a non-destructive copy-based updater, not a fully transactional package manager. If an interruption occurs, backups are retained; re-run the release installer or restore individual backed-up files. It does not attempt to auto-merge local source modifications. Always use a version-control commit for custom code changes.

### Backups and project safety
- The installer skips identical files.
- It never copies from, deletes or overwrites `datasets/`, `tools/`, `weights/`, `outputs/`, `reports/`, `.venv/`, `_state/`, or `_update_backups/`.
- User-owned `configs/local.yaml` and `configs/local.json` are also protected.
- Previous back-ups are not automatically deleted.
- Third-party clones are updated only when the user deliberately does so; the metadata-acquisition tool does NOT run `git pull`.
