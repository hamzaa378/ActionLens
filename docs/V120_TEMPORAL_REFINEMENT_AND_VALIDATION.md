# ActionLens v0.12.0: Frozen temporal refinement and defensible evaluation

## Baseline and motivation

Protected Windows-verified baseline: v0.11.0 tests 294/294 PASS, P01_11
TSM model inference 281 windows/168 stride-derived events, MP4 84.051s with
84.2304s maximum, v0.11 diagnostic pair agreement 0.469484 (213 eligible
midpoint windows), internal single-video temporal mAP 0.229159. EPIC annotation
labels were repeatedly inspected. These results **cannot establish generalization**.

The primary bottleneck is temporal localization. At IoU 0.1 / 0.3 / 0.5,
P01_11 internal F1 scores are 0.3101 / 0.2342 / 0.1392. Model top-1 scores
are *not* probabilities of correctness.

## Implemented

- Original v0.8 TSM inference weights, checkpoints, journals and model source are
  entirely untouched. The accepted v0.9.1 summary and MP4 are untouched.
- Two completely frozen, **model-only** top-5 temporal-fusion candidates at 1s
  grid resolution: `V120_RECALL_TOP5_CONSENSUS` and
  `V120_PRECISION_TOP5_CONSENSUS`. A window's contribution is weighted by
  temporal proximity to its middle. Prediction gaps remain abstentions, not
  invented negative events or ground-truth boundaries.
- All candidate events are independent of annotations. Both fixed presets are
  evaluated side by side with the original stride-derived detections. The
  program never selects the highest-scoring candidate.
- Optional post-hoc comparison reports internal per-class temporal mAP across
  IoU 0.1–0.5 and micro precision/recall/F1 at five thresholds. These numbers
  are not the official EPIC Challenge scorer.
- Auditing recomputes model-only outputs and checks their identity; post-hoc
  scores are separately labeled and never influence model selection.
- Optional five-participant video-macro paired protocol (with participant-
  clustered percentile intervals) is only enabled when **five previously
  uninspected, distinct participant groups** and explicit exclusion of all
  training participant IDs are provided. Inspection declarations are user-
  supplied and cannot be independently authenticated by the program.

## Commands, always from a new PowerShell session

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_66_VERIFY_V120_SOURCE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Source tests failed' }
& .\RUN_67_FROZEN_TEMPORAL_CANDIDATES_V120_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Model-only experiment failed' }
& .\RUN_68_POSTHOC_TEMPORAL_COMPARISON_V120_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Exploratory comparison failed' }
& .\RUN_69_AUDIT_TEMPORAL_V120_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Audit failed' }
& .\RUN_71_OPEN_TEMPORAL_DASHBOARD_V120_FRESH_WINDOWS_CMD.cmd
```

Outputs live under `reports/v120/`. Model-only output may be run safely
before any ground truth is available. The post-hoc command requires the
original official annotation source.

## Five-participant follow-up: NOT currently runnable

1. Verify fresh source-video ownership and labels from
   `EPIC_100_validation.csv`. Obtain new media in authorized ways and run
   **complete** EPIC TSM prediction for each video. The current full video
   inference runner defaults to P01_11, so adapt the runner with tested per-
   video options before attempting new IDs; never relabel P01_11 as independent.
2. Copy `configs/v120_heldout_manifest.example.json` to the protected,
   user-edited `configs/v120_heldout_manifest.json`.
3. Fill `training_participant_ids` using independently verified training
   participant metadata (cannot leave empty), and add at least five new
   distinct participant videos with
   `{ "video_id":"P##_XX", "participant_id":"P##", "inspection_status":"new_uninspected" }`.
   These placeholders are **not actual video IDs**. Training/evaluation
   overlap is rejected.
4. Run `RUN_70_HELDOUT_MULTI_VIDEO_V120_FRESH_WINDOWS_CMD.cmd`. If any
   checks or files are missing the command fails without a score.
5. Freeze the candidate strategy before inspecting new video scores. This
   manifest and the participant list need a documented audit trail.

## Research claims that are **not** supported yet

This release does not retrain or fine-tune the TSM backbone, improve official
challenge mAP, calibrate class scores, produce object boxes, claim official
Top-5 verb/noun accuracy, or establish a proven increase in recognition F1.
Any observed gain on P01_11 is post-hoc development evidence only.

Reference: EPIC-KITCHENS official Action Recognition task uses trimmed clips
and top-1/top-5 verb, noun, and joint action accuracy; official Detection uses
mAP over IoU 0.1–0.5. https://epic-kitchens.github.io/2026
