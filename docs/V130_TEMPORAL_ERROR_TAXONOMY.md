# ActionLens v0.13.0 — Temporal error taxonomy and evidence audit

## What is new

This release interprets the **existing** frozen v0.12 temporal comparison on
`P01_11`, without modifying the pretrained TSM weights, detections, or final
highlight MP4. The reported comparison says original stride events obtain the
highest internal mAP, while the top-5 consensus presets improve F1 at loose
temporal IoU thresholds and lose quality at stricter thresholds.

The v0.13 diagnostic classifies all detections at temporal IoU 0.1, 0.3, 0.5:

* True positives: identical EPIC verb/noun pair, one-to-one GT match above IoU.
* False positives: repeated same-pair detections, same-pair timing mismatch,
  wrong action pair overlapping an annotated interval, no annotated overlap.
* False negatives: annotated action with same-pair insufficient overlap,
  action mislabeled by overlapping prediction, or no overlapping prediction.
* Matched localization: mean absolute start/end boundary errors and mean IoU.
* Every taxonomy count is checked against the shared v0.12 scorer. The v0.12
  post-hoc metric JSON is **recomputed in full** from source and must match
  before this report is generated. Existing outputs are not overwritten.

Predictions overlapping no annotation are **not** asserted to be true background;
EPIC labels may be incomplete. Errors and IoU values in this diagnostic are not
the official challenge metrics, are not independent evidence of improvement,
and may not be used to choose a winning method on `P01_11`.

## What to run (fresh PowerShell)

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_72_VERIFY_V130_SOURCE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'v0.13 source gate failed' }
& .\RUN_73_GENERATE_TEMPORAL_ERRORS_V130_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'v0.13 generation failed' }
& .\RUN_74_AUDIT_TEMPORAL_ERRORS_V130_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'v0.13 reproducibility audit failed' }
& .\RUN_75_OPEN_TEMPORAL_ERROR_DASHBOARD_V130_FRESH_WINDOWS_CMD.cmd
```

If v0.12 post-hoc comparisons have not been generated on this machine, run
`RUN_67_FROZEN_TEMPORAL_CANDIDATES_V120_FRESH_WINDOWS_CMD.cmd` and
`RUN_68_POSTHOC_TEMPORAL_COMPARISON_V120_FRESH_WINDOWS_CMD.cmd` first.

## Outputs

- `reports/v130/P01_11_temporal_error_taxonomy.json`: full structured
  diagnostic with per-event review and input SHA256 identity.
- `reports/v130/P01_11_temporal_error_review.html`: offline table and top
  high-confidence disagreement examples; not a ranking of frozen methods.

No GPU inference required. Existing checkpoint, model report and v0.9.1 MP4
remain protected. Requires the previously acquired official `EPIC_100_validation.csv`,
verb class CSV and noun class CSV.

## Research next stage

Do not declare the recall/precision consensus winner from `P01_11`.
To improve the real model, define a genuinely independent protocol and evaluate
multiple new videos before selecting a temporal decoder. Use v0.12 multi-video
gate with five distinct participant IDs and declared training-group exclusions
for strong participant-disjoint claims. Check that such groups are actually
available; if not, report within-participant/EPIC validation results with
appropriately weaker conclusions. Obtain an organizer-compatible evaluation
before reporting action mAP as a challenge score.
