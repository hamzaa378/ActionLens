# ActionLens v0.8.1 — Restricted checkpoint diagnostic

## Why this release exists
The user confirmed Windows v0.8.0: source installation PASS and 164/164 regression tests PASS. The official EPIC TSM `weights_only=True` survey reported `WEIGHTS_ONLY_COMPATIBILITY_BLOCKED` without showing its underlying error in the terminal.

**v0.8.1 diagnoses, not bypasses, this incompatibility.** No unrestricted deserialization, automatic global allowlisting, model substitution, or claims of EPIC GPU inference.

## Run in a fresh Windows PowerShell
```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_40_DIAGNOSE_EPIC_TSM_FRESH_WINDOWS_CMD.cmd
Get-Content .\reports\v081\tsm_checkpoint_diagnostic.json -Raw
```

The diagnostic records checkpoint size/SHA-256, ZIP metadata and pickle global names **without executing pickle**, available `torch.serialization.get_unsafe_globals_in_checkpoint` static findings, and the full restricted `torch.load(weights_only=True)` blocker. A successful diagnostic is not successful inference.

**Upload** `reports\v081\tsm_checkpoint_diagnostic.json` (or the terminal output). The exact error and tensor layout determine the next safe compatibility remedy. The original protected checkpoint and source tree must not be altered. Do not use `torch.load(weights_only=False)`.

## Dependencies and provenance
Works in the existing Python 3.12 / torch 2.14.1 CUDA project environment. The official research Git repository is stored under protected `tools/epic100_official_action_models`, checkpoint under `weights/epic100/tsm_rgb.ckpt`. The local SHA from earlier verified download was `b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c` but it is **not** a published authenticated checksum.

## Research readiness
v0.7 covered 29/77 distinct ground-truth action pairs in 84.2304s of selected footage on P01_11. This is post-hoc overlap, not model accuracy. EPIC temporal action inference remains blocked until actual checkpoint loader and architecture compatibility pass, followed by Windows GPU and held-out evaluation. Keep validation P01_11 out of training/tuning decisions.
