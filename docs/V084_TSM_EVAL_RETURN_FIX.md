# ActionLens v0.8.4: EPIC TSM legacy evaluation-mode compatibility fix

## Evidence from Windows v0.8.3 run

- 194/194 regression tests passed. Original research source and ~93 MB checkpoint are available in protected local directories.
- Restricted tensor reading succeeds; local SHA-256 is pinned, not a third-party authenticity signature.
- `load_official_tsm` previously executed `network = network.to(device).eval()` and returned `(None, 'model.')`. Consequently v0.8.3 crashed in `model.state_dict()` after passing the strict state load.
- Pinned official source `src/models/tsm.py` implements `TSM.train(self, mode=True)` without returning `self`. Consequently `.eval()` mutates `training` but returns `None` for this legacy subclass.

## Patch

The loader now runs `network = network.to(device)` then `network.eval()` **as a separate statement**, and checks that a valid `torch.nn.Module` remains in eval mode. `torch.load(weights_only=True)` and `load_state_dict(strict=True)` are unchanged. No use of `strict=False` and no insecure fallback.

The 5 new regression tests exercise the **actual project loader** using an opt-in-free fake research TSM that reproduces `train` without return. They check strict full-parameter loading, evaluation state, classifier values, modern ordinary-module behavior, and rejection of missing parameters.

## Windows verification (fresh PowerShell session)

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_45_VERIFY_V084_EVAL_FIX_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "v0.8.4 foundation failed" }
& .\RUN_46_TSM_STRICT_MODEL_GATE_V084_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) {
    Get-Content ".\reports\v084\tsm_strict_compatibility.json" -Raw
    throw "Strict EPIC TSM compatibility blocked"
}
& .\RUN_36_EPIC_TSM_8_WINDOWS_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) {
    Get-Content ".\reports\v080\tsm_inference_status.json" -Raw
    throw "Eight-window EPIC model inference failed"
}
```

To reduce risk, run full-video only after the above gate. The optional full-video command is `RUN_37_EPIC_TSM_FULL_VIDEO_FRESH_WINDOWS_CMD.cmd`; it writes a progress journal. Post-hoc evaluation remains a separate command `RUN_38_EVALUATE_EPIC_TSM_FRESH_WINDOWS_CMD.cmd`.

## Protected state

The managed ZIP update never replaces `datasets/`, `tools/`, `weights/`, `.venv/`, `outputs/`, `reports/`, `_state/`, or `_update_backups/`. The installer backs up changed managed source files before copying. The original validation video, older predictions and checkpoint remain untouched.

## Acceptance

The 194 existing regression tests must pass, plus the five loader/gate regression tests. The actual Windows checkpoint model gate and GPU inference require the user's native execution; offline development tests do not prove them.
