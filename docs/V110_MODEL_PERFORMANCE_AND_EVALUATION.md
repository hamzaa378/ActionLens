# ActionLens v0.11.0 — Model performance statistics

## Scope and baseline

The project has a complete 281-window EPIC-KITCHENS-trained TSM inference result for `P01_11`, with exact model provenance and a verified 84.051-second highlight (ActionLens v0.9.1). This release adds **independent performance measurement**, not retrained weights or invented improvements. The original video, model predictions, object captions, and v0.9 MP4 remain unchanged.

The script reads `outputs/v080_epic_tsm/P01_11_tsm_windows.json`; it verifies the on-disk checkpoint SHA-256 before calculating anything. All outputs go to `reports/v110`.

## Commands in new Windows PowerShell

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_61_VERIFY_V110_SOURCE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Regression failed' }
& .\RUN_62_MODEL_ONLY_STATISTICS_V110_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Model profiling failed' }
& .\RUN_63_POSTHOC_MODEL_EVALUATION_V110_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Exploratory GT evaluation failed' }
& .\RUN_65_AUDIT_MODEL_STATISTICS_V110_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Statistic provenance audit failed' }
& .\RUN_64_OPEN_PERFORMANCE_DASHBOARD_V110_FRESH_WINDOWS_CMD.cmd
```

## Model-only evidence (no ground truth loaded)

- Top-1 confidence mean, median, P10, P90, distribution in ten bins, and top-1 vs top-2 pair margin.
- Counts of high-confidence (score >= 0.70), low-confidence (< 0.30), and ambiguous (< 0.08 top1–top2 margin) windows. Thresholds are descriptive and NOT tuned on the inspected video.
- Number of predicted verb, noun, and verb–noun classes; most frequent action/object pairs, pair changes, and video-quarter composition.
- End-to-end inference wall time, windows/sec, media seconds processed per wall second, and effective milliseconds per window (includes FFmpeg decode/overhead; not network throughput or model-only latency).
- Official EPIC class lookup keys are used only to display names; this is **not** reading action ground truth.

**Never label a mean confidence score as accuracy.** A high softmax score is not proof of correctness or calibration.

## Exploratory ground-truth metrics

`RUN_63` *only* reads `EPIC_100_validation.csv` after the model predictions have been finalized:

- Midpoint-overlap, clip-level verb/noun/action top-1 agreement and joint top-5 hit rate, skipping unannotated and conflicting labels. This is **not** official trimmed-clip EPIC accuracy.
- Macro recall over GT classes represented in the eligible clips. Report eligibility counts, gaps, and GT-label ambiguity.
- One-to-one class-aware temporal TP, FP, FN, precision, recall and F1 at temporal IoU = 0.1, 0.3 and 0.5.
- Existing internal single-video temporal mAP over GT pairs and IoU 0.1–0.5. It is **not** the organizer's dataset-wide mAP.
- Confidence-score reliability bins, heuristic score-vs-empirical-correctness gap and abstention/coverage tradeoff at fixed thresholds. This is NOT validated calibration and has no Brier/NLL claim.
- Errors in top 20 (GT verb/noun -> predicted verb/noun); post-hoc coverage of v0.3, v0.7, v0.9 summaries at the same selection budget.
- Side-by-side unmodified v0.9 stride events versus **fixed, pre-existing** v0.10 model-only top-5 temporal consensus, not auto-selected by scores.

## Scientific validity and improvement pathway

`P01_11` has been inspected repeatedly. It is acceptable for exploratory error analysis but **must not be used to tune fusion weights, thresholds, calibration or hyperparameters while claiming held-out performance**. The repeated 281 windows are correlated; do not bootstrap them as if they were independent videos, and do not construct a confidence interval from this single video.

To demonstrate improved model performance, fix a model-and-selection configuration on training/development participants, evaluate the **untouched** configuration on multiple unseen participants/videos, then report top-1/5 verb, noun and action classification; class-balanced recall; temporal IoU mAP and F1; highlight coverage, distinct action coverage, FPVSum human-highlight F1 (when available); video-category accuracy (once the organizer's class vocabulary is confirmed); and latency on the same device. Use participant- or video-clustered confidence intervals and paired comparisons across videos. Official EPIC 100 action-recognition metrics include top-1/5 accuracy and class-average recall, while temporal action detection uses mAP at defined tIoU thresholds. See https://epic-kitchens.github.io/2020-100 .

The performance dashboard is **fully offline** HTML/SVG. It uses no CDN, external scripts or remote assets. Every number can be regenerated and audited from frozen sources.

## Final outstanding work

- Independent participant-disjoint multi-video generalization.
- Validate temporal boundaries and localize actions more accurately.
- Calibrate model scores using a proper development set, then freeze calibration and evaluate independently.
- Train/fine-tune or compare a stronger EPIC model without leaking validation labels.
- Optional spatial object detector for genuine bounding-box claims, if useful to action-aware coverage.
- Actual organizer video-label vocabulary and FPVSum human-highlight evaluation.
