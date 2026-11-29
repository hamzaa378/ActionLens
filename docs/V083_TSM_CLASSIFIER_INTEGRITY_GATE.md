# ActionLens v0.8.3 — Strict TSM classifier integrity gate

## Windows problem observed

The user's native v0.8.2 run passed **179/179** tests, the restricted checkpoint survey, and reached the post-load check with `Unexpected classifier shape after strict loading`. In the v0.8.2 implementation that message occurs only after `load_official_tsm()` returns, and that function uses an exact state-key/shape mapping and `load_state_dict(strict=True)`. Thus the failure likely lies in the redundant top-level classifier attribute check. The actual loaded model still requires direct device verification; the available development container does not contain the 93 MB user checkpoint.

## Changes

- New `src/actionlens/epic_tsm_v083_gate.py` checks registered state-dictionary keys for `new_fc.weight`/`new_fc.bias`, allowing a nested module, requiring **397 x 2048** weights and **397** biases.
- Checks checkpoint tensor shapes, data types, and element-for-element equality after the pre-existing strict model load. It cannot accept a missing/uninitialized head.
- New `scripts/verify_tsm_strict_v083.py` pins the *locally observed* source commit `e8e1a791944305c33adef09a966c51c0dfef0d38` and checkpoint SHA-256 `b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c`. These are reproducibility guards, **not independently authenticated official signatures**.
- New `RUN_43_TSM_STRICT_MODEL_GATE_V083_FRESH_WINDOWS_CMD.cmd` explicitly opts in to import research code; old `RUN_41` forwards to it.
- New `RUN_44_VERIFY_V083_PATCH_FRESH_WINDOWS_CMD.cmd` runs complete regression tests, EPIC split-integrity check, and the non-executing source/asset gate.
- Writes `reports/v083/tsm_strict_compatibility.json` without overwriting the prior blocker report in `reports/v082`.
- Never uses `weights_only=False`, `strict=False`, model initialization fallback, or held-out labels for inference.

## Standalone Windows acceptance

From any fresh PowerShell window, with the v0.8.3 package installed in the same permanent directory:

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_44_VERIFY_V083_PATCH_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'v0.8.3 source test failed' }
& .\RUN_43_TSM_STRICT_MODEL_GATE_V083_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) {
    Get-Content '.\reports\v083\tsm_strict_compatibility.json' -Raw
    throw 'v0.8.3 strict model gate did not match'
}
```

Enter `MODEL` when prompted. The desired status is `V083_TSM_STRICT_GATE: STRICT_MODEL_STATE_MATCHED` with `REAL_EPIC_VIDEO_INFERENCE: NOT_YET_RUN`.

Only after that passes:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_36_EPIC_TSM_8_WINDOWS_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) {
    Get-Content '.\reports\v080\tsm_inference_status.json' -Raw
    throw 'EPIC eight-window GPU inference failed'
}
```

Enter `INFER` at the prompt. This is where actual predictions and CUDA execution can finally be verified. Review `outputs/v080_epic_tsm/P01_11_tsm_windows.json` only after a successful run. Full-video (`RUN_37`) must remain blocked until eight windows succeed. Do not redownload checkpoint or overwrite cached predictions.

## Status boundaries

Development source tests: **194/194 passed** using CPU PyTorch and isolated mocks. Tests include a synthetic *strictly loaded* nested classifier and intentional tensor corruption cases. Official research checkpoint, original full video and RTX 4060 are **not available inside this development runtime**. Therefore neither native Windows strict compatibility nor EPIC GPU inference is claimed until Windows logs confirm them.

## Security and preservation

Release installer is manifest-verified and backs up changed managed files. The updater excludes `datasets`, `tools`, `weights`, `outputs`, `reports`, `_state`, `.venv`, and `_update_backups`. The user-owned original EPIC footage, official model code, checkpoint, cached R3D-18 and v0.3–v0.7 outputs are not modified. The checksum pins help detect accidental changes but do not establish the publisher's identity.
