# ActionLens v0.10.0 — Predicted action/object labels and review

## What is in scope

The ActionLens challenge requires **verb + noun** actions and important original-video highlights. Accordingly, this release labels model-predicted action *nouns*, such as `plate`, `pizza`, `knife`, `tray`, and `cloth`, alongside actions such as `wash`, `cut`, `take`, and `put`. It also produces an offline timeline review and a separate optionally captioned MP4. This is a task-relevant explanatory feature.

**Do not call these object detections.** EPIC RGB TSM is a clip-level verb/noun classifier. Its noun prediction does **not** tell us where an object is in a frame. We do not draw bounding boxes, claim pixel/instance masks, track object IDs, or claim every physical object was observed. All distinct top-1 **predicted noun classes** are catalogued, including low-scoring ones, with score, occurrence count, and overlap with the selected highlights. Low-confidence class labels may be wrong. Only model events scoring at least 0.20 are put on the preview captions; that score is not calibrated confidence.

A future independent object detector (e.g. a compatible spatial model) could add spatial boxes, but it requires its own model/license, validation, compute, and evidence. It is **not** part of v0.10.0.

## Source and integrity

Uses the Windows-verified v0.9.1 baseline, **without rerunning inference**:

- `outputs/v080_epic_tsm/P01_11_tsm_windows.json` (281 real EPIC windows, 168 model events).
- `outputs/v090_epic_highlights/P01_11_epic_highlights.json`, `...mp4`, diagnostics.
- `reports/v090/P01_11_posthoc_comparison.json` and the pinned research checkpoint.
- Official class-name-only CSVs: `datasets/epic_kitchens/annotations_source/EPIC_100_{verb,noun}_classes.csv`.

The code calls the independent v0.9.1 artifact lineage audit before creating labels. It **does not read action/validation ground truth for selection, captions, or video category**. Class-vocabulary CSVs are allowed and required. The `label` field in accepted v0.9.1 JSON remains `UNKNOWN_VIDEO_CATEGORY`.

## Commands from a fresh Windows PowerShell session

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_56_VERIFY_V100_SOURCE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Source tests failed' }
& .\RUN_57_GENERATE_ACTION_OBJECT_LABELS_V100_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Object/action labels failed' }
& .\RUN_58_OPEN_ACTION_REVIEW_V100_FRESH_WINDOWS_CMD.cmd
& .\RUN_60_AUDIT_ACTION_OBJECT_LABELS_V100_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Label audit failed' }
```

Optional caption-burned video:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_59_RENDER_LABELED_MP4_V100_FRESH_WINDOWS_CMD.cmd
# Type LABELS to approve the separate export.
if ($LASTEXITCODE -ne 0) { throw 'Captioned video blocked' }
& .\RUN_60_AUDIT_ACTION_OBJECT_LABELS_V100_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Captioned video audit failed' }
```

`RUN_59` requires FFmpeg built with the `subtitles`/libass filter (typical Gyan Windows build). If unavailable, the `.srt` sidecar and HTML/CSV/JSON reports remain usable. It never overwrites the accepted v0.9.1 MP4.

## Outputs

All under `outputs/v100_object_labels/`:

- `P01_11_action_review.html`: offline timeline, approximate model-only action intervals, reviewable predicted object inventory, provisional video-family hypothesis.
- `P01_11_action_review.json`: detailed 1-second top-5 voting grid, ambiguities, provisional activity-family hypothesis, and limitation notes.
- `P01_11_evidence_grid.csv`: per-bin model evidence and uncertainty indicators.
- `P01_11_predicted_objects.json`, `.csv`: **all distinct top-1 model-predicted nouns**, source-time distribution, average score, selected-highlight presence; explicitly no bounding boxes.
- `P01_11_highlight_captions.json`: caption time mapping from original source intervals into concatenated highlight playback time, including action and object names.
- `P01_11_labeled_preview.srt`: captions for action/object pairs in the accepted selected highlights.
- `P01_11_labeled_preview.mp4` (optional): **separate** burned-in text label video; original MP4 unaffected.
- `P01_11_labeled_preview_render_audit.json` (optional): independent encoded duration check.

`RUN_60` regenerates expected reports and verifies they exactly match model-only outputs; if the optional MP4 exists, it probes duration and audio presence. No media or weights are embedded in the redistributable source ZIP.

## Video-level activity label

A non-trained **provisional** family such as `cleaning_and_washing`, `food_preparation`, or `object_handling` is derived from the weighted top-1 model verbs for human review. Its vote-share is not calibrated confidence, not a trained classifier, and **not an official challenge video label**. That requirement remains unresolved until the allowed class taxonomy and training/evaluation protocol are available.

## Limitations and research safeguards

1. The review uses 1-second voting bins over 4-second sampled clips. Proposed boundaries are heuristic and can be wrong, especially across transitions.
2. Top-5 class scores are not complete probability distributions over all verb–noun pairs. No score calibration claim.
3. `P01_11` is an explored validation video. Any coverage improvements are exploratory; do not tune or claim benchmark generalization on it.
4. Caption timing is mapped to concatenated selected source intervals, not frame-exact post-encoding timelines. The optional MP4 is independently duration-checked.
5. The official checkpoint local hash is reproducibility evidence, not independent provenance authentication.
6. FPVSum human-highlight F1, official action mAP, trained video-level labels, and spatial object detectors remain pending.

## Next research steps

Freeze v0.9.1 and v0.10.0 on `P01_11`, design **independent** unseen-video experiments, validate boundary refinements and uncertainty against appropriate held-out annotations, add an official-video-label classifier once the taxonomy is provided, and assess whether a separately verified spatial object detector materially improves the challenge metric. Do not add a detector solely for appearance or assume a noun class provides a bounding box.
