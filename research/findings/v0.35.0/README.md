# v0.35.0 — Adaptive spatial recognition: observed training-pilot findings

## Purpose and method

ActionLens aims to recognize egocentric actions and object interactions, localize events, and generate duration-constrained highlights. v0.34 sampled 64 anchors each from five previously inspected EPIC training videos. Of 320 anchors, 233 had an eligible, unambiguous midpoint label (71 unannotated, 16 ambiguous). A fixed pretrained TSM was evaluated with center, side and zoom crops across temporal contexts. The v0.35 Stage B replay scores six confidence-gated routing policies and three controls on the same cached predictions. Routing uses prediction scores, not labels. No additional GPU inference or retraining occurred.

## Results

| Policy | Correct / 233 | Agreement | Estimated forwards (320 anchors) |
|---|---:|---:|---:|
| `always_multiscale` | 131 | 56.22% | 3840 |
| `always_noun` | 133 | 57.08% | 3840 |
| `center_long70` | 133 | 57.08% | 960 |
| `joint_entropy60` | 133 | 57.08% | 1014 |
| `joint_margin10` | 132 | 56.65% | 1860 |
| `joint_margin20` | 130 | 55.79% | 2211 |
| `noun_entropy60` | 133 | 57.08% | 1095 |
| `noun_margin10` | 133 | 57.08% | 1338 |
| `noun_margin20` | 132 | 56.65% | 1644 |

Stage A (prior Windows console): matched four-second panorama improved from 125 to 131 correct, but the center long70 reference achieved 133. Exploratory leave-one-participant-out policy selection with a one-correct training gain yielded 128/233, and with a two-correct gain yielded 133/233. Stage B conservative selection retained the reference on all five folds (133/233). No adaptive policy improved overall agreement. Noun margin 0.10 corrects one and introduces one action error, preserves top-5 agreement (197/233), and improves noun correctness from 178 to 179.

Joint-score margin bins show 27/90 (30%), 24/48 (50%), 24/32 (75%), 29/34 (85.29%) and 29/29 (100%) observed agreement from lowest to highest margin. This is descriptive, not a calibrated guarantee. The highest-margin bin has only 29 eligible anchors. The center reference binary correctness Brier score is 0.16987 and ten-bin ECE 0.05922; unconditional multiscale yields 0.19076 and 0.15789, respectively.

## Efficiency and decision

Noun margin 0.10, noun entropy 0.60 and joint entropy 0.60 preserve 133/233 while reducing estimated forward counts versus unconditional four-view inference by 65.16%, 71.48% and 73.59%. All still cost more than the 960-forward center baseline. Counts assume three center forwards plus nine extra per triggered anchor, not measured latency or real conditional execution. Retain `center_long70`; no automatic promotion.

## Evidence and limitations

The supplied Windows Stage B evidence archive passed ZIP CRC and all 12 included report SHA-256 checks; two local review files were deliberately omitted. Aggregate fields were cross-checked against the detailed result and count identities. This public export omits the plan fingerprint and raw per-video/participant reports. The underlying prediction caches and media were not provided for independent reproduction in this review; no separate Windows RUN_180/RUN_182 console log was supplied. The earlier source release reported 969 cumulative regression executions; these are source tests, not accuracy results. The public fixture is synthetic.

All recognition results are exploratory on an inspected training cohort. Anchors within a video are correlated; no independent test accuracy, official temporal mAP, FPVSum F1, summary-quality gain, or real GPU speedup is claimed. Protected development labels were not scored and weights were unchanged according to the recorded report. Next: genuinely new participant data, interaction-aware recognition, dense temporal localization and 15% summary evaluation.
