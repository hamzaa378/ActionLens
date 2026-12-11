# ActionLens v0.9.0 — Full EPIC-T100 inference and non-oracle summarization

## Proven current checkpoint (Windows 2026-11-22)
- v0.8.4 installed in `C:\Users\<user>\Downloads\ActionLens`; native tests **199/199 PASS**.
- Original official EPIC-T100 RGB TSM source commit `e8e1a791944305c33adef09a966c51c0dfef0d38` (local Git pin).
- Restricted `weights_only=True` model load, exact `strict=True` state match, model eval-mode gate **PASS**.
- Local checkpoint SHA256 `b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c`, 320 tensors; local checksum is not an official signature.
- RTX 4060 CUDA **PASS** on eight video windows; outputs include model-derived verb/noun pairs and seven stride-localized events. **Full 281-window EPIC TSM inference is NOT YET WINDOWS VERIFIED**.
- The eight-window output is a pilot over the first ~18 seconds of the 561.536-second `P01_11` video, not a valid full-video summary.

## New in v0.9.0
1. `actionlens.epic_selection_v090`: strict checks for full model output and 281-window timeline continuity; confidence + pair novelty + temporal diversity selection; deterministic, non-overlapping 15% highlights.
2. Model-only JSON with official EPIC verb/noun vocabulary; no validation data used when selecting highlights.
3. 0.25-second selected-duration export margin for FFmpeg rounding, plus hard encoded-duration rejection if the MP4 exceeds 15%.
4. Model output provenance check verifies checkpoint hash and sidecar; compares model event JSONL with window report.
5. Read-only post-hoc comparisons to frozen v0.3 and v0.7 and internally defined temporal mAP; explicit caution on repeated validation inspection.
6. Complete video preflight verifies pinned official source commit, TSM checkpoint digest and video metadata; copies eight-window outputs into a protected pilot snapshot before the full run overwrites them.
7. Read-only acceptance audit checks full data, output JSON, encoded MP4 duration, action list, and comparison report.

## Windows workflow — fresh PowerShell
Download the new ZIP to Downloads and install using the included `INSTALL_OR_UPDATE_WINDOWS.ps1` into the **same** permanent folder. Never extract a release over the project manually.

Then, in a fresh PowerShell terminal:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_47_VERIFY_V090_SOURCE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "v0.9 source verification failed" }

& .\RUN_48_FULL_EPIC_TSM_V090_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "Full EPIC model inference failed or was cancelled" }

& .\RUN_49_SELECT_EPIC_HIGHLIGHTS_V090_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "EPIC model selection failed" }

& .\RUN_50_RENDER_EPIC_MP4_V090_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "EPIC MP4 render failed" }

& .\RUN_51_COMPARE_EPIC_WITH_BASELINES_V090_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "Comparison failed" }

& .\RUN_52_V090_ACCEPTANCE_GATE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "v0.9 acceptance failed" }
```

`RUN_48` prompts `FULL`. `RUN_50` prompts `RENDER`. One command at a time is recommended; full video inference could consume significant compute time. The inherited inference journal can resume interruption only for the same file, checkpoint, source commit and sampling configuration.

## Outputs
- `outputs/v080_epic_tsm/P01_11_tsm_windows.json`: model predictions for **all** windows; replaces prior 8-window artifact once complete.
- `outputs/v090_epic_highlights/preserved_v084_eight_window_pilot/`: original partial artifacts snapshot.
- `outputs/v090_epic_highlights/P01_11_epic_highlights.json`: model-only action/hightlight selection.
- `outputs/v090_epic_highlights/P01_11_epic_highlights.mp4`: original-footage preview after explicit rendering.
- `outputs/v090_epic_highlights/P01_11_epic_highlights_diagnostics.json`: model provenance, window count, selected and encoded durations.
- `reports/v090/P01_11_posthoc_comparison.json`: independent GT diagnostics on one previously inspected validation video.
- `reports/v090/acceptance_gate.json`: technical acceptance results.

## Limitations
- EPIC logits classify **overlapping clips**; event boundaries are derived from strides, not trained temporal action boundary detection. Temporal mAP is an internal exploratory diagnostic, not an organizer score.
- No video-level label classifier yet. `label` remains `UNKNOWN_VIDEO_CATEGORY`; not final contest-compliant.
- No FPVSum frame-level human importance F1 or category label accuracy yet.
- `P01_11` has been inspected repeatedly. The three-system comparison is exploratory only. For defensible research findings, freeze algorithms and evaluate additional untouched videos.
- Full 15% limit applies to encoded MP4 in v0.9; 0.25 seconds reserved so selected footage is slightly below 15%, not equal to baseline to the last frame.

## Preservation contract
The ZIP contains managed Python source, scripts, tests, docs and command launchers. The installer never replaces `datasets`, `tools`, `weights`, `.venv`, `outputs`, `reports`, `_state`, `_update_backups` or local configs; it backs up every changed managed file. Previous baselines remain intact.
