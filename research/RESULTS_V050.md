# ActionLens v0.50 — Consolidated experimental findings

## Study design
Development: five previously inspected videos (P21, P22, P24, P28, P30), 2,751 eligible anchors, nested participant-disjoint development CV. Held-out: P18_01 and P32_01, 662 processed anchors, 347 eligible, selected for local availability and recorded participant separation; official training metadata shows no participant overlap, but exact pretrained checkpoint exposure is not independently established. The frozen final model used only the five development participants. Two held-out participants are insufficient for confirmatory inference. No automatic promotion.

## v0.50A — temporal neural recognition

| Method | Correct / eligible | Action accuracy | Macro F1 | Internal mAP | Verb accuracy | Noun accuracy | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| balanced_ensemble | 1600/2751 | 58.16% | 0.3896 | 0.3712 | 68.85% | 75.46% | 0.1893 | 0.0233 |
| equal_scale | 1581/2751 | 57.47% | 0.4371 | 0.4000 | 68.63% | 75.97% | 0.1806 | 0.0196 |
| factorized | 1642/2751 | 59.69% | 0.4135 | 0.3936 | 70.05% | 76.63% | 0.1777 | 0.0212 |
| local_attention | 1367/2751 | 49.69% | 0.2967 | 0.3020 | 65.21% | 67.36% | 0.1911 | 0.0238 |
| neural_ensemble | 1392/2751 | 50.60% | 0.2984 | 0.3013 | 65.72% | 68.19% | 0.1930 | 0.0207 |
| reference | 1530/2751 | 55.62% | 0.3878 | 0.3384 | 67.14% | 74.59% | 0.1803 | 0.0237 |
| selected | 1642/2751 | 59.69% | 0.4135 | 0.3936 | 70.05% | 76.63% | 0.1777 | 0.0212 |
| tcn | 1405/2751 | 51.07% | 0.3021 | 0.2984 | 65.90% | 68.59% | 0.1914 | 0.0228 |

## v0.50B — guarded interaction recognition

| Method | Correct / eligible | Action accuracy | Macro F1 | Internal mAP | Verb accuracy | Noun accuracy | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| context_residual | 1619/2751 | 58.85% | 0.4112 | 0.3921 | 69.39% | 76.81% | 0.1763 | 0.0299 |
| equal_scale | 1581/2751 | 57.47% | 0.4371 | 0.4000 | 68.63% | 75.97% | 0.1806 | 0.0196 |
| factorized | 1642/2751 | 59.69% | 0.4135 | 0.3936 | 70.05% | 76.63% | 0.1777 | 0.0212 |
| interaction_guarded | 1642/2751 | 59.69% | 0.4135 | 0.3936 | 70.05% | 76.63% | 0.1777 | 0.0212 |
| interaction_residual | 1619/2751 | 58.85% | 0.4090 | 0.3909 | 69.39% | 76.74% | 0.1760 | 0.0257 |
| interaction_strict | 1642/2751 | 59.69% | 0.4135 | 0.3936 | 70.05% | 76.63% | 0.1777 | 0.0212 |
| reference | 1530/2751 | 55.62% | 0.3878 | 0.3384 | 67.14% | 74.59% | 0.1803 | 0.0237 |
| selected | 1642/2751 | 59.69% | 0.4135 | 0.3936 | 70.05% | 76.63% | 0.1777 | 0.0212 |

## v0.50D — held-out recognition

| Method | Correct / eligible | Action accuracy | Macro F1 | Internal mAP | Verb accuracy | Noun accuracy | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| equal_scale | 67/347 | 19.31% | 0.1691 | 0.1831 | 48.70% | 27.95% | 0.1639 | 0.2217 |
| factorized | 77/347 | 22.19% | 0.1943 | 0.1961 | 50.14% | 29.68% | 0.1880 | 0.2187 |
| reference | 70/347 | 20.17% | 0.1789 | 0.1668 | 49.57% | 28.24% | 0.1625 | 0.1856 |

The temporal CNN and local attention underperformed factorized recognition. The interaction residual improved correctness AUROC/Brier slightly but introduced more action errors than it corrected; the guarded variants retained factorized accuracy. The held-out factorized gain is 7/347 (+2.02 percentage points) over reference, with a 37.50 percentage-point development-to-held-out gap. Noun accuracy drops to 29.68%; the ECE increase shows calibration does not transfer reliably.

### Held-out participant breakdown

| Video | Eligible | Reference correct | Equal-scale correct | Factorized correct |
|---|---:|---:|---:|---:|
| P18_01 | 99 | 13 | 11 | 14 |
| P32_01 | 248 | 57 | 56 | 63 |

## Summary planning
All new plans use an exact 15% interval budget (encoded duration not tested here). Historical controls retain their original near-15% intervals. Metrics are structural or ground-truth action-coverage proxies, not judgments of importance or human satisfaction.

### Development (v0.50C)

| Policy | Annotated events ≥50% covered | Mean annotation duration coverage | Complete predicted events | Continuous clips | Internal predicted-event cuts |
|---|---:|---:|---:|---:|---:|
| confidence | 129/1204 | 16.89% | 60 | 131 | 128 |
| continuity_factorized | 175/1204 | 16.45% | 173 | 55 | 10 |
| historical_hybrid_task | 163/1204 | 17.06% | 133 | 75 | 61 |
| historical_reference | 168/1204 | 16.64% | 120 | 116 | 50 |
| semantic_consensus | 174/1204 | 16.88% | 154 | 98 | 20 |
| semantic_equal_scale | 179/1204 | 16.57% | 132 | 104 | 69 |
| semantic_factorized | 170/1204 | 16.81% | 137 | 99 | 33 |
| uniform | 201/1204 | 15.79% | 228 | 20 | 40 |

### Project-held-out (v0.50D)

| Policy | Annotated events ≥50% covered | Mean annotation duration coverage | Complete predicted events | Continuous clips | Internal predicted-event cuts |
|---|---:|---:|---:|---:|---:|
| continuity_factorized | 21/103 | 17.38% | 39 | 12 | 3 |
| semantic_consensus | 21/103 | 19.81% | 28 | 20 | 10 |
| semantic_equal_scale | 20/103 | 19.21% | 20 | 21 | 19 |
| semantic_factorized | 20/103 | 18.61% | 26 | 22 | 13 |
| uniform | 15/103 | 15.32% | 42 | 8 | 16 |

Uniform sampling leads development annotation-event coverage (201/1,204), so it is a necessary control. On held-out videos, continuity and consensus each cover 21/103 vs 15/103 for uniform. Continuity reduces internal event cuts. These do not prove human preference.

## Research limitations and next steps
- No official challenge score, independently verified backbone-unseen test, human preference result, or validated hand-object contact.
- Original raw inputs and frame-level predictions are private and absent from this public snapshot. Metrics and hashes can be audited; exact inference requires the owner’s local inputs.
- P18/P32 are no longer untouched once their results are inspected; use a new cohort for confirmation after tuning.
- Prioritize cached top-k noun oracle/error diagnostics, domain-adaptive active-object perception, uncertainty and abstention, and blinded summary review.
- Retain earlier negative findings and uniform sampling as controls. Do not train or rerun inference merely to publish this snapshot.
