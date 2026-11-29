# ActionLens v0.4.0 Technical Implementation and QA

## Research/data objective
Read the full EPIC-KITCHENS-100 train/validation annotation schema instead of using only metadata and video IDs. Build a clean supervised feature-window bridge for future action recognition while preserving a strict distinction between **ground truth** and **model-generated predictions**. Evaluate the motion/novelty baseline against known ground-truth action intervals, to quantify what it retains before adding ML.

## Inputs on user Windows installation
- Verified raw `datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P01/videos/P01_11.MP4`
- `datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv`
- `datasets/epic_kitchens/annotations_source/EPIC_100_verb_classes.csv`
- `datasets/epic_kitchens/annotations_source/EPIC_100_noun_classes.csv`
- `outputs/v030_baseline/P01_11_baseline.json`
- `ffprobe` in PATH

## Commands (fresh Windows PowerShell session)

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_18_VERIFY_ACTION_FOUNDATION_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw "Action foundation failed" }
```

Run stages separately if needed:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_14_EPIC_ACTION_DIAGNOSTIC_FRESH_WINDOWS_CMD.cmd
& .\RUN_16_BUILD_ACTION_WINDOWS_FRESH_WINDOWS_CMD.cmd
& .\RUN_15_ACTION_MODEL_READINESS_FRESH_WINDOWS_CMD.cmd
```

The `RUN_17` evaluator is only for real model prediction files; **do not** feed it validation ground truth as if it came from inference.

## Data handling
1. EPIC class files have `id,key,instances,category`; `instances` is a string representation of an alias list, parsed via `ast.literal_eval`.
2. The labeled EPIC CSV has `video_id,narration_id,start_timestamp,stop_timestamp,verb,verb_class,noun,noun_class` plus additional official fields.
3. Action timestamps use HH:mm:ss.SS or HH:mm:ss.SSS and should be compared in seconds to FFprobe media duration.
4. `P01_11` is in the validation split. It may be used to diagnose baseline overlap and later evaluate pretrained models but should NOT be used to fit a model or select hyperparameters for its evaluation.
5. Analysis outputs are generated in reports and processed metadata only. No original media or annotations are overwritten.

## Internal diagnostic definitions
- `gt_action_instance_coverage`: the fraction of annotated GT action intervals with at least 10% temporal overlap from selected highlights.
- `distinct_pair_coverage`: proportion of distinct (verb_class, noun_class) GT pairs that have a covered instance.
- `selected_fraction`: selected JSON highlight duration / FFprobe source duration.

**These are custom internal diagnostics; do not label them the organizer's Action Coverage or Highlight F1.**

## Model prediction schema
A model adapter must output a JSONL file of action detections:

```
{"video_id":"P01_11","verb_class":0,"noun_class":2,"start":0.0,"end":1.89,"confidence":0.82}
```

For every line, verb/noun IDs must be EPIC-compatible, intervals within the actual video, and confidence between 0 and 1. The evaluator rejects duplicate predictions, invalid values and wrong video IDs. There is no model adapter providing the output yet. **Do not use GT as pseudo-predictions**.

## Next implementation for v0.5
- Resolve official pretrained TSM (EPIC RGB) checkpoint compatibility in an isolated reproducible environment.
- Implement model-specific frame sampler, preprocessing, and real inferencer.
- Verify 97 verb/300 noun prediction heads and mapping of top-k results to official class files.
- Run measured predictions on a few held-out videos; only then calculate temporal action mAP.
- Add temporal smoothing/non-maximum suppression and actual action-guided candidate ranking.
- Keep baseline results as a fixed comparison and preserve model/data provenance.

## Verification requirements
`RUN_18` must report 58 passing source tests (as checked in packaging environment) and three stage passes on real P01_11. The test count may grow in later releases. Record terminal output, diagnostics, and any failures before claiming native compatibility.
