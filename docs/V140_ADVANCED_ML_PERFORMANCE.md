# ActionLens v0.14.0 — recognition performance and fixed temporal-sequence candidate

## Why this is a large research/evaluation update

The v0.13 taxonomy found that at IoU=.3 the original TSM had 131 false positives:
106 wrong action pairs overlapping an annotated action, 18 same-pair timing/overlap
errors, and 7 with no labeled overlap. This means boundaries alone cannot repair
recognition. The v0.12 consensus presets reduced loose-IoU false positives but
also reduced internal mAP. We retain v0.9.1's accepted video and frozen TSM as baseline.

## Implemented in v0.14

1. **Annotation-free score profile:** top-1 score/margin, top-5 mass and omitted
   tail, time-quarter breakdown, inference throughput. No accuracy claim.
2. **Frozen TOP-5 sequential reranking:** Viterbi dynamic programming restricted
   to the original five joint action pairs per 4s window; predeclared natural-log
   switch penalty `0.55`. No training, threshold fitting, GT, or new model weights.
   Generates an alternative 2s-grid temporal event list; never replaces baseline.
3. **Separate exploratory scoring:** 4-way wrong-pair attribution (correct,
   wrong noun, wrong verb, both); verb/noun/pair macro and weighted F1; joint
   top-5 reachability; top-1 score versus correctness bins; binary top-1 Brier;
   10-bin score gap, risk–coverage and AURC, pair-agreement changes, changed labels
   and corrected/new errors, internal temporal mAP and IoU .1–.5 series.
4. **Fixed candidate lineage:** complete 281-window source required, real local
   checkpoint SHA256 required, model-only candidate saved before any supervised
   scoring, source sha embedded, reproducibility audit fails when reports modified.
5. **Separate multi-video protocol:** manifest for >=5 NEW participant-disjoint
   videos, training participant exclusions, frozen predictions and a declared
   no-automatic-winner policy. Paired deltas and participant-clustered bootstrap
   intervals are issued only once actual multiple-group evidence exists; not from
   correlated windows within P01_11. Training participant declarations and
   inspection history must be externally audited.
6. **Portable HTML dashboard** (fully offline, no external JS/cloud content).

## Windows workflow from a fresh PowerShell window

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
$steps = @(
    'RUN_77_FROZEN_MODEL_ONLY_V140_FRESH_WINDOWS_CMD.cmd',
    'RUN_78_EXPLORATORY_PERFORMANCE_V140_FRESH_WINDOWS_CMD.cmd',
    'RUN_79_AUDIT_PERFORMANCE_V140_FRESH_WINDOWS_CMD.cmd'
)
foreach ($step in $steps) {
    & ".\$step"
    if ($LASTEXITCODE -ne 0) { throw "ActionLens failed at $step" }
}
& .\RUN_80_OPEN_ML_DASHBOARD_V140_FRESH_WINDOWS_CMD.cmd
```

Reports are under `reports/v140/`. Full GPU inference is **not rerun**.

## Independent evaluation, later

Build a JSON manifest of the form:

```json
{
  "protocol": "ACTIONLENS_V140_LOCKED_SEQUENCE_EVALUATION",
  "frozen_before_scoring": true,
  "predictions_locked_before_ground_truth": true,
  "selection_rule": "NO_AUTOMATIC_WINNER_SELECTION",
  "baseline_id": "V080_STRIDE_DERIVED_EVENTS",
  "candidate_id": "V140_FROZEN_TOP5_SEQUENCE_DP",
  "training_participant_ids": ["P80", "P81"],
  "videos": [
    {"video_id": "P10_01", "participant_id": "P10", "inspection_status": "new_uninspected", "prediction_sha256": "replace_with_existing_full_report_sha"}
  ]
}
```

The above is **illustrative only**. Supply 5+ real new video IDs from 5+ different
participants, authentic training-participant exclusions and actual immutable
prediction hashes. Never use the example participant IDs as evidence. Run
`RUN_81_PARTICIPANT_BENCHMARK_V140_FRESH_WINDOWS_CMD.cmd <manifest.json>`.
No scores or uncertainty intervals exist until real independent videos are scored.

## Honest reporting

- No retraining, parameter fine-tuning, official action-mAP, official video label,
  or FPVSum human F1 implemented in this release.
- `P01_11` is a repeatedly inspected validation video: all annotated results
  are exploratory; do not select a method from those numbers.
- The top-5 pairs are truncated. Brier refers to **binary correctness of the
  chosen top-1 pair**, not multiclass Brier over all 397 classes. Empirical
  ECE and AURC on correlated windows are descriptive only.
- Time boundaries come from existing overlapping windows; the fixed sequence
  candidate is not a new trained temporal localization network.
- No object bounding boxes: object names refer to EPIC noun class predictions.
