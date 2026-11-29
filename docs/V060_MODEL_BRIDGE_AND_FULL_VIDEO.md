# ActionLens v0.6.0 — Full-video model preview and independent EPIC bridge

This is a **source foundation**, not yet a challenge-ready EPIC action recognizer.
The live Windows user has verified v0.5.0 CUDA inference with torch 2.14.1+cu126,
torchvision 0.29.1+cu126, NVIDIA GeForce RTX 4060 Laptop GPU, and 8 R3D-18
Kinetics-400 4-second windows on `P01_11`.

## Why this update exists

The eight predictions included `dunking basketball`, `cleaning shoes`, `knitting`
and `making pizza`. They demonstrate actual model inference but are not reliable
EPIC verb/noun detections. We must not convert them to the EPIC labels by guessing.
The first eight windows cover a small fraction of P01_11's 561.536-second source.

## New workflows, in order

1. `RUN_24_VERIFY_V060_FOUNDATION_FRESH_WINDOWS_CMD.cmd`: offline tests, checkpoint
   readiness report, and ML environment report. No network requests.
2. `RUN_22_PRETRAINED_FULL_VIDEO_FRESH_WINDOWS_CMD.cmd`: explicitly type `FULL`.
   This reuses the existing signed/verified torchvision R3D18 checkpoint and
   inference code. Do **not** launch if you do not want full-video GPU inference.
   Outputs to `outputs/v050_pretrained/P01_11_r3d18_kinetics_predictions.json`.
   v0.6 writes a `.partial.json` progress journal after each completed window;
   an interrupted run resumes only when source path, file size, mtime, checkpoint
   hash and window settings match. Preserve this journal if interrupted.
3. `RUN_26_GENERIC_PREVIEW_FRESH_WINDOWS_CMD.cmd`: selects **up to** 15% of
   duration using full-video generic R3D18 predictions (no export, quick).
   It refuses partial inference by default.
4. `RUN_27_GENERIC_PREVIEW_MP4_FRESH_WINDOWS_CMD.cmd`: type `RENDER` to
   explicitly render a new local MP4 using selected intervals.
5. `RUN_28_COMPARE_GENERIC_WITH_BASELINE_FRESH_WINDOWS_CMD.cmd`: post-hoc
   diagnostic vs the prior frozen v0.3 motion/novelty summary. Reads GT only
   **after** both selections have been independently created. Reports coverage
   deltas, **not** action mAP or highlight F1.
6. `RUN_25_CLONE_OFFICIAL_EPIC_SOURCE_FRESH_WINDOWS_CMD.cmd`: type `CLONE` to
   retrieve the official EPIC model research repo into protected `tools/`.
   **No** changes to the working Python venv, no checkpoint auto-loading.
7. **Optional** `powershell.exe -NoProfile -ExecutionPolicy Bypass -File
   .\RUN_29_DOWNLOAD_OFFICIAL_EPIC_TSM_WINDOWS.ps1 -ConfirmDownload`:
   retrieves the official TSM RGB checkpoint to `weights/epic100/tsm_rgb.ckpt`
   through a resumable `.part` file. The file is only SHA-256-fingerprinted and
   signature/size-checked; it is **never** deserialized in v0.6.0.

## Why not simply `torch.load` a downloaded research checkpoint?

PyTorch checkpoint formats may contain Python pickle code. Deserializing a file
without a verified provenance and matching architecture can be unsafe, and
legacy research code may be incompatible with Python 3.12 + modern torchvision.
This release does not promise a working TSM adapter. v0.7.0 should isolate and
validate the official model implementation, compare outputs to official examples,
then create independently timed detections.

## EPIC model output importer

`python scripts/import_epic_detections_v060.py --help`

Expected predictions JSONL (one record per predicted interval):

```json
{"video_id":"P01_11","verb_class":3,"noun_class":12,"start":10.0,"end":12.5,"confidence":0.73}
```

A sidecar named `<predictions.jsonl>.provenance.json` is mandatory and must
contain these keys:

```json
{
  "source_kind": "MODEL_GENERATED_EPIC_100",
  "video_id": "P01_11",
  "time_source": "MODEL_PREDICTED_INDEPENDENT_OF_ANNOTATION_BOUNDARIES",
  "checkpoint_sha256": "<actual 64-digit checkpoint SHA-256>",
  "model_name": "<exact independent model name>"
}
```

The importer refuses annotation-derived times, unknown class IDs and missing
model provenance. It translates approved EPIC class IDs to official verb/noun
strings, selects non-overlapping highlights up to 15% of duration, and optionally
renders an MP4. This is an integration contract, not a new model.

**Important:** Stating that a file is model-generated does not independently
prove its source; the input's generation pipeline must be separately verified.
Challenge-ready evaluation requires a correct video-level `label`, official
class vocabulary, complete temporal detections, and organizer validation.

## What v0.6 cannot yet do

- Run trained EPIC-100 TSN/TRN/TSM directly from a Lightning checkpoint.
- Predict EPIC verb and noun classes from P01_11 with the existing generic model.
- Compute credible official EPIC action mAP or FPVSum highlight F1.
- Claim competition-compliant action or label outputs from generic model results.

## Preservation and licensing

ZIP installer preserves local `datasets/`, `weights/`, `tools/`, `outputs/`,
`reports/`, `.venv/`, `_state/`, and `_update_backups/`. Old source is backed up.
Official EPIC baseline code is CC BY-NC 4.0; refer to upstream terms and avoid
repackaging its model weights without permission. Do not add original videos or
third-party weights to the public GitHub repository.
