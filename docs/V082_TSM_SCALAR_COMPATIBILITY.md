# ActionLens v0.8.2 — Checkpoint survey fixed, next strict model test

## Verified evidence supplied by user
- v0.8.1 Windows restricted read: `RESTRICTED_STATE_DICT_READABLE`.
- TSM checkpoint 97,616,687 bytes; SHA-256 `b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c` (local integrity only).
- 320 state tensors; head `model.new_fc.weight`: [397,2048].
- Previous v0.8.0 survey failure: `Invalid tensor shape for model.base_model.bn1.num_batches_tracked`, a legitimate 0-dimensional BatchNorm scalar.
- Actual EPIC TSM trained model inference has not been shown yet.

## Windows instructions
Fresh PowerShell, from `%USERPROFILE%\Downloads\ActionLens` after installing this release:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_42_VERIFY_V082_PATCH_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Source verification failed' }
& .\RUN_35_TSM_SAFE_TENSOR_SURVEY_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Restricted tensor survey failed' }
& .\RUN_41_TSM_STRICT_MODEL_GATE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { Get-Content '.\reports\v082\tsm_strict_compatibility.json' -Raw; throw 'Strict model compatibility failed' }
& .\RUN_36_EPIC_TSM_8_WINDOWS_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { Get-Content '.\reports\v080\tsm_inference_status.json' -Raw; throw 'Eight-window EPIC inference failed' }
```

When prompted, type `MODEL` for strict model construction and `INFER` for the eight-window actual video test. All scripts use the existing Python venv and protect datasets, model weights and outputs. The strict gate imports code from your separately cloned official model repository. It never runs unknown pickle constructors and does not install legacy dependencies.

## Expected reports
- `reports/v080/tsm_weights_only_survey.json`: `SAFE_TENSORS_INSPECTED_NOT_MODEL_INFERENCE`; scalar count > 0.
- `reports/v082/tsm_strict_compatibility.json`: `STRICT_MODEL_STATE_MATCHED` or `STRICT_MODEL_COMPATIBILITY_BLOCKED` with actionable error.
- `reports/v080/tsm_inference_status.json`: completion or precise blocker for eight independent windows.

## Cautions
- A 397 x 2048 tensor is consistent with a 97-verb plus 300-noun head but alone does not establish correct class ordering or a working model.
- Only full strict `model.load_state_dict(..., strict=True)` and successful forward inference establish execution compatibility.
- The output is clip-level classification, with stride-derived approximate timestamps, not GT action localization.
- Never tune selection parameters using validation annotations.
