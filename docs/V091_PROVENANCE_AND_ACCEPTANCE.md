# ActionLens v0.9.1: full EPIC model-output lineage and acceptance

**Observed Windows results (reported by user)**: v0.9.0 source gate 224 tests PASS; official EPIC TSM FULL inference succeeded 281/281 windows, CUDA RTX 4060, 168 stride-derived action intervals. Full prediction report says 154.531 seconds runtime for inference; not a media export duration. This does **not** imply v0.9 high-level highlight selection/render/comparison/acceptance has run.

## Why there were two seemingly contradictory diagnostics

The uploaded `P01_11_tsm_highlights.json` and `P01_11_tsm_highlights_diagnostics.json` are outputs from the **legacy v0.6 external-prediction importer** (`release: 0.6.0`, `status: EXTERNAL_EPIC_MODEL_OUTPUT_IMPORT_NOT_INFERENCE_VERIFIED`, `label: UNKNOWN`). They are distinct from the intended v0.9 outputs `outputs/v090_epic_highlights/P01_11_epic_highlights.json` and `_diagnostics.json`. The old importer conservatively says JSONL import alone does not prove GPU inference; the direct Windows log plus model's full inference report are separate stronger evidence. Do not change the older data or retroactively relabel it.

## New v0.9.1 code

- `actionlens.evidence_v091.audit`: read-only chain check across **281-window** inference JSON, independent detection JSONL+sidecar, local checkpoint SHA256, model class vocabularies, deterministic v0.9 model-only selection, action labels, output diagnostics, optional post-hoc evaluation, and independently probed MP4 duration. It explicitly refuses legacy summary statuses.
- `RUN_53_V091_INSPECT_EPIC_LINEAGE_FRESH_WINDOWS_CMD.cmd` allows a pending diagnostic if v0.9 selection has not been generated yet; it never falsely reports final acceptance.
- `RUN_54_V091_STRICT_EVIDENCE_GATE_FRESH_WINDOWS_CMD.cmd` requires actual v0.9 selection JSON+diagnostics, an MP4 under the 15% limit, and v0.9 post-hoc comparison. It writes `reports/v091/P01_11_lineage_audit.json` on success.
- `RUN_55_VERIFY_V091_SOURCE_FRESH_WINDOWS_CMD.cmd` verifies the regressions; no GPU or original media download required.

## Recommended order (fresh PowerShell session)

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_55_VERIFY_V091_SOURCE_FRESH_WINDOWS_CMD.cmd
& .\RUN_53_V091_INSPECT_EPIC_LINEAGE_FRESH_WINDOWS_CMD.cmd
& .\RUN_49_SELECT_EPIC_HIGHLIGHTS_V090_FRESH_WINDOWS_CMD.cmd
& .\RUN_50_RENDER_EPIC_MP4_V090_FRESH_WINDOWS_CMD.cmd
& .\RUN_51_COMPARE_EPIC_WITH_BASELINES_V090_FRESH_WINDOWS_CMD.cmd
& .\RUN_52_V090_ACCEPTANCE_GATE_FRESH_WINDOWS_CMD.cmd
& .\RUN_54_V091_STRICT_EVIDENCE_GATE_FRESH_WINDOWS_CMD.cmd
```

When `RUN_50` asks, type `RENDER` to authorize the encode. Check `$LASTEXITCODE` after every command. This sequence reuses full TSM outputs, **does not rerun GPU inference**, and preserves the original 1.97 GiB EPIC video. Keep original v0.3 and v0.7 summary outputs frozen for reproducible comparisons.

## Limitations and study protocol

A local artifact-chain check is not an independent attestation of GPU execution or published official action mAP. EPIC action start/end boundaries are inferred from the 4s/2s sliding clips, not true boundary detection. `UNKNOWN_VIDEO_CATEGORY` is honest until a supported video-level classification taxonomy and trained/validated labeler are implemented. P01_11 validation ground truth has been repeatedly examined, so comparison on it is **exploratory, not an unbiased held-out benchmark**. No FPVSum human summary F1 is claimed. Model labels should be retained without oracle corrections. For generalization, select frozen hyperparameters and evaluate videos not previously inspected.
