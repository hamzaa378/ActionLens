# v0.7.0 — full-budget generic selection + EPIC model asset preflight

## Verified checkpoint carried forward (reported by Windows operator)

- v0.6.0 updater PASS; 115/115 Python tests PASS.
- P01_11 downloaded with official MD5 verification (prior source acquisition), full R3D-18 Kinetics-400 GPU inference 281/281 windows PASS.
- v0.6 generic summary selected 60.0 / 84.2304 seconds, actual MP4 probe 60.06 seconds.
- Post-hoc GT overlap: v0.3: 34/148 instances, 26/77 unique GT pairs (84 s);
  v0.6: 29/148 instances, 24/77 unique GT pairs (60 s). Duration is NOT matched.
- Official EPIC TSM source was NOT cloned and checkpoint was NOT installed as of latest supplied state.

## New work

- `src/actionlens/budgeted_selector_v070.py` consumes genuine generic R3D inference metadata; performs diverse, score-ranked, full-budget selection. NEVER reads GT.
- `scripts/run_diverse_preview_v070.py` optionally exports MP4 from original video, using a separate versioned output tree.
- `scripts/compare_three_v070.py` uses GT strictly POST HOC to compare frozen v0.3, v0.6 and v0.7 summaries; reports duration mismatch and no official metric claim.
- `scripts/split_integrity_v070.py` checks video ID overlap between EPIC train and validation CSVs.
- `src/actionlens/epic_tsm_security_v070.py` inspects official research checkpoint ZIP integrity without extraction, torch.load or pickle; it cannot establish authenticity.
- `RUN_29_DOWNLOAD_OFFICIAL_EPIC_TSM_WINDOWS.ps1` now checks PyTorch ZIP archive contents before promoting a `.part` file, and never deserializes downloaded research weights.

## Windows commands (fresh PowerShell, project folder assumed below)

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_30_VERIFY_V070_FOUNDATION_FRESH_WINDOWS_CMD.cmd
& .\RUN_31_DIVERSE_PREVIEW_FRESH_WINDOWS_CMD.cmd
& .\RUN_33_THREE_WAY_COMPARE_FRESH_WINDOWS_CMD.cmd
```

Optional MP4 render (explicit `RENDER` prompt):

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_32_RENDER_DIVERSE_MP4_FRESH_WINDOWS_CMD.cmd
```

Official source/weights are opt-in and can be large / require an available upstream URL:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_25_CLONE_OFFICIAL_EPIC_SOURCE_FRESH_WINDOWS_CMD.cmd
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_29_DOWNLOAD_OFFICIAL_EPIC_TSM_WINDOWS.ps1" -ConfirmDownload
& .\RUN_34_EPIC_TSM_ASSET_GATE_FRESH_WINDOWS_CMD.cmd
```

These source/asset steps are **not** EPIC neural inference. The old official repository uses a legacy dependency stack; validation of a modern or isolated runtime is still required. The official authors note nonstandard preprocessing: mean and std were both `[0.485, 0.456, 0.406]` in the released baseline.

## Output paths

- `outputs/v070_diverse_preview/P01_11_diverse_preview.json`
- `outputs/v070_diverse_preview/P01_11_diverse_preview_diagnostics.json`
- `outputs/v070_diverse_preview/P01_11_diverse_preview.mp4` (only if render opted in)
- `reports/v070/three_way_coverage_comparison.json`
- `reports/v070/official_tsm_asset_gate.json`
- `reports/v070/split_integrity.json`

## Scientific validity

- Generic Kinetics pseudo-labels are not EPIC verb and noun detections; JSON output contains `actions: []` and `label: UNCLASSIFIED_GENERIC_KINETICS` deliberately.
- P01_11 is EPIC validation data. Do not use its annotations to tune model weights, thresholds or selection hyperparameters.
- The 15% budget is about *selected interval duration*. Video encoder output may differ by a small number of frames; both measures are saved.
- The output is a side-project demonstration, not an official Samsung challenge-compliant entry. Do not report action mAP, FPVSum human highlight F1 or improved generalization until a genuine EPIC model is evaluated on a held-out collection.

## Next technical gate

1. Opt-in clone official source and download/check official checkpoint.
2. Map original TSM PyTorch Lightning architecture and weight keys in an isolated compatibility environment; avoid arbitrary `torch.load(weights_only=False)` on untrusted files.
3. Validate model output head shapes 97 verbs and 300 nouns, correct sampling/preprocessing and input pipeline.
4. Perform real EPIC GPU inference on a small *unannotated* clip; retain output provenance independent of GT.
5. Only then benchmark multiple video IDs and train/development/held-out splits.
