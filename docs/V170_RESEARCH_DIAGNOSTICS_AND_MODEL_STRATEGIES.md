# ActionLens v0.17 — ML diagnostics and train-only strategy ablations

## Verified entry point

Windows v0.16 source 507/507 tests; the user ran P02/P03/P04 TRAIN and P05/P06 DEVELOPMENT through v0.15, and the deterministic provenance audit passed. In the uploaded v0.15 development report:

- Frozen participant manifest digest `21734ae21e4dfa525086e24c71a5e928b08c6a9c0a86a4d070af3115a1db1da9`.
- 83 eligible P05/P06 windows: TSM top-1 32/83 (38.5542%); reranker 33/83 (39.7590%); one correction, zero introduced errors.
- Equal-participant development mean Δ joint-pair agreement +0.009434, mean internal temporal mAP Δ +0.003911; P06 temporal mAP worsened slightly. Not an official benchmark or statistically reliable gain.
- Trained correctness calibrator pooled binary Brier about 0.23667 versus original proxy 0.24099; does not improve underlying action labels.
- P02/P03/P04: 449 top-5-recoverable training windows, of which P04 contributes 288, or ~64%. Other 195 eligible training windows contain GT outside the top five.

## New independent components

1. **Frozen development report review (read-only):** validates run IDs, model fingerprint and count arithmetic; generates a local HTML report and JSON. It opens no development annotation labels and trains no model. The only inputs are the already frozen fit, development and reranker model files, plus the manifest/checkpoint identity gate. Requires run `RUN_98`.
2. **Train-participant leave-one-out (LOPO):** for each P02, P03 and P04 participant, fit three fixed strategies using the other two and evaluate the third. P05/P06 is never loaded. This means training folds are not the same as the main v0.15 full 3-participant fit.
   - `original_v150_9_feature`: existing nine-feature regularized top-five reranker.
   - `balanced_9_feature`: same fixed nine features, optimizer and regularization, but each training participant has equal total gradient weight; examines P04 dominance.
   - `rank_score_only`: same softmax learner with temporal-neighbor features fixed to zero; tests whether spatially local context provides value beyond original rank and scores.
3. **Replay audit:** regenerate the frozen development-review and train-only LOPO reports and reject changed outputs.

No ML weights, source prediction reports, original videos or accepted highlights are overwritten. The three alternative models exist in memory only during train-only cross-validation; results are diagnostic and **not** promoted. No automatic algorithm winner selection, hyperparameter sweep using development annotations or statistical confidence interval from 2–3 participants.

## Windows commands

From a fresh PowerShell session after installing v0.17:

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
$steps = @(
  'RUN_97_VERIFY_V170_SOURCE_FRESH_WINDOWS_CMD.cmd',
  'RUN_98_FROZEN_DEV_REVIEW_V170_FRESH_WINDOWS_CMD.cmd',
  'RUN_99_TRAIN_ONLY_LOPO_V170_FRESH_WINDOWS_CMD.cmd',
  'RUN_100_AUDIT_ML_DIAGNOSTICS_V170_FRESH_WINDOWS_CMD.cmd'
)
foreach ($step in $steps) {
  & ".\$step"
  if ($LASTEXITCODE -ne 0) { throw "Stopped at $step" }
}
& .\RUN_101_OPEN_ML_DIAGNOSTICS_V170_FRESH_WINDOWS_CMD.cmd
```

Frozen JSON and local HTML are under `reports\v170`, keyed by the first 16 hex digits of the manifest digest. Do not rerun inference or redownload media.

## Model strategy gate after v0.17

LOPO is a *training-only* sensitivity analysis, not an unseen-participant challenge score. Next potentially useful pathways: (a) more labeled EPIC training participants with locked train/dev/test grouping, (b) small regularized TSM classifier-head fine-tuning while maintaining frozen-backbone comparison, (c) controlled 8-frame vs 16-frame temporal sampling, (d) object-aware noun disambiguation only with independently verified object features, (e) dedicated temporal boundary model. Track top-1 pair accuracy, class-balanced macro F1, true GT-outside-top-five rate, mAP tIoU 0.1–0.5, confidence Brier/ECE, VRAM and throughput. No improvement claim until independently tested.

No P01 / inspected validation data can be used for fitting or selecting models, and developer-reviewed P05/P06 should not become a final held-out benchmark.
