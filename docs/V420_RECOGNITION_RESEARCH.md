# ActionLens v0.42.0 — Recognition research and unified Studio

Baseline: v0.41.0 HF1, native 1088 tests passed. No previous functional source changes. No data, weights or old reports modified. This is a development candidate; native v420 validation pending.

## Implemented

- `recognition_v420.py`: top-five reranking of existing 97×300 joint scores, bounded neighboring reference consensus, exact noun alias support and optional train-CSV compatibility counts. Original scores are not calibrated. No weight changes to TSM.
- `domain_models_v420.py`: opt-in Faster R-CNN MobileNetV3-FPN detector, randomly initialized (no automatic downloads); train with local reviewed normalized boxes. Geometry MLP uses 12 fingertip, wrist, box, detection-confidence and persistence features, trained with human-confirmed binary contact labels. Neither is a new pretrained egocentric checkpoint. Training and validation are participant-disjoint; exact image/geometry duplicates rejected; no automatic promotion. Validation is not an official benchmark. Detector precision/recall at score .5 and IoU .5, truncated to at most 12 predictions/image; not COCO mAP. The contact model can attenuate proximity support but does not establish real contact.
- `label_pack_v420.py`: extract selected frames from the frozen five-video training cohort; existing detections are separate proposals, not targets. Last two participant IDs reserved for validation. Human review mandatory before training. Dataset images must not be published.
- `studio_v420.py`: adaptive selection using common reference predicted metrics: at least 94% of reference confidence, 95% of reference predicted event coverage, no loss of diversity or temporal-quarter coverage, at least 5% fewer runs, and within one second of budget. Fallback reference. These are experimental thresholds, not fitted or independent. New policy plans remain opt-in. Fresh processing invokes existing v390 and v400 engines, then v420; it creates separate immutable intermediate jobs and renders historical reference in intermediate steps. Reuse uses completed v400 jobs and skips TSM/MediaPipe inference. Optional domain detector inference re-decodes the original video. Neural inference is not replayed in audit; no-contact candidate plans replay using cached evidence. Legacy reference interval metadata stripped in v420 exports only, so strict editor schema accepts them.
- `evaluation_v420.py`: local training-video diagnostic after selection (no fitted prior or experimental models); frozen local evaluation inputs for EPIC validation metadata, excluding train and previously used participants and declared checkpoint training participants. This gate may reject every available candidate; no claim of independently authenticated checkpoint provenance. Internal per-video temporal mAP, not official challenge score. FPVSum adapter expects independently converted, media-fingerprinted human intervals and reports mean/max duration-overlap F1. No official FPVSum format conversion or organizer scoring claimed. No actual held-out media/labels provided here.
- `desktop_v420.py`: unified fresh and reuse GUI, source selection, ratio and variant choice, device and detector settings. Browser review inherited from HF1 with adaptive decision text and normalized intervals. Actual Windows GUI/editor interaction still requires user acceptance.

## Local verification

From permanent project folder after installing: RUN_208_VERIFY_V420_SOURCE_FRESH_WINDOWS_CMD.cmd (expected cumulative 1116 tests with HF1), RUN_209_RETROSPECTIVE_V420_FRESH_WINDOWS_CMD.cmd (frozen v410 reports), RUN_211_SMOKE_V420_DOMAIN_MODELS_FRESH_WINDOWS_CMD.cmd (synthetic object training/reload; torch/torchvision required). No new model download.

`python scripts/studio_v420.py --mode reuse --video PATH --base-job V400_JOB --job NEW_JOB --ratio 0.15 --policies reference event_coverage task_aware adaptive`

`python scripts/studio_v420.py --mode audit --video PATH --job NEW_JOB`

`python scripts/studio_v420.py --mode score-train-job --video PATH --job NEW_JOB --output reports/v420/NEW_JOB_train.json`

For unseen fresh footage: `python scripts/studio_v420.py --mode fresh --video PATH --job NEW_JOB --ratio 0.15 --policies reference adaptive --device auto`. For fresh job use at most 44 characters (suffixes for intermediate jobs). Use a different job ID if an earlier one completed; reuse completed v400 intermediate jobs rather than overwriting them.

GUI: RUN_210_OPEN_V420_STUDIO_FRESH_WINDOWS_CMD.cmd. Test original playback, sampled overlay toggle, summary variant playback, search, reference interval loading and export. Export JSON from review.html; to render the edited video:

`python scripts/studio_v420.py --mode edit --video PATH --job NEW_JOB --edit PATH_TO_EDIT_JSON --output NEW_EDIT_ID`

Output is `outputs/v420_edits/NEW_EDIT_ID/edited.mp4`. Review/edit JSON is tied to the plan fingerprint. Invalid, overlapping or over-budget edits rejected. Browser behavior not exercised automatically here (JS syntax check only).

## Domain data and training (opt-in)

`python scripts/studio_v420.py --mode prepare-labels --output datasets/v420_label_pack --samples-per-video 12`

Use the included images and proposal metadata to **manually** complete `objects_review.json` and `interaction_review.json`. Each image entry uses image relative to spec directory, SHA-256, participant, split, reviewed boolean and objects with label and normalized xyxy box. Complete all target objects before setting reviewed=true; empty reviewed records are confirmed negative images. Contact records require a genuine binary human label, and exact duplicates must be removed. Delete ambiguous contact records, never treat null as false. Participant roles fixed. Do not train on unreviewed proposals. The 60-frame default is a pilot annotation pack, insufficient for claims of strong recognition accuracy. Expand labeled training data before relying on these models. Model code initializes from random weights; separately sourced pretrained weights require a compatible architecture and explicit verified provenance. No pretrained interaction model is integrated by this release.

`python scripts/studio_v420.py --mode train-objects --spec datasets/v420_label_pack/objects_review.json --output weights/v420/kitchen_candidate --device cuda --epochs 10 --authorize-train`

`python scripts/studio_v420.py --mode train-interaction --spec datasets/v420_label_pack/interaction_review.json --output weights/v420/contact_candidate --device cuda --epochs 10 --authorize-train`

Use the two optional checkpoints only in a new experimental job with `--domain weights/v420/kitchen_candidate --contact weights/v420/contact_candidate`. `--train-prior` adds train-CSV pair frequency evidence; do not use it for the already inspected training-job scoring. No automatic deployment. Training saves weights and manifest, not a trusted accuracy guarantee.

## Independent evaluation readiness

Use `configs/v420_evaluation.example.json` as schema illustration. Copy to a new local file and fill with real completed v420 jobs and absolute source paths, actual model checkpoint hash and independently researched provenance. Do not leave placeholders. Use `--mode freeze-eval --spec SPEC --output reports/v420/holdout_plan.json`, record the printed canonical plan hash, then `--mode score-eval --plan reports/v420/holdout_plan.json --plan-sha256 HASH --output reports/v420/holdout_score.json`. For FPVSum use kind `fpvsum_intervals` and real video IDs and add `--truth` with normalized interval JSON conforming to `configs/v420_fpvsum.example.json`. Each annotator's intervals must be in seconds, bound to source hash and duration. Independently verify conversion and source dataset license. These are local diagnostic adapters only; no official scoring or independent accuracy claim is made. No dataset acquisition is automatically started.

## Local evidence

21 new tests passed, 152 earlier focused tests passed (173 total executions). Synthetic detector one-epoch fit/reload succeeded; precision and recall both zero on toy data. Synthetic contact MLP trained/reloaded. FFmpeg actual audio render and edit test passed, real P30 cache replay passed with partial reconstructed class vocabulary (31 observed noun keys, not full official vocabulary), JS syntax check passed. Five-video retrospective guard selection retained reference three times, selected event coverage once, task aware once; annotation instances half-covered 163 vs reference 168, runs 108 vs 116, diversity 22.6 vs 21.8. Do not promote. The actual P30 cached reranker changed 20/629 labels; correctness not measured. See `docs/V420_OFFLINE_RESULTS.json`. Full native regression suite, real training, official independent benchmarks and GUI acceptance still pending.

## HF1 — exact rendering reuse and performance diagnostics

The cumulative HF1 installer repairs a missing v420 installation; the original v420 archive already contained `scripts/studio_v420.py`. Internal version remains 0.42.0. Recognition, selection, detector settings, codecs and historic v390/v400/v410 modules are unchanged. `render_reuse_v420.py` reuses an already-audited v400 variant only for the same source SHA-256, duration, exact ordered start/end timestamps and ratio. Reuse within the current job avoids re-encoding identical adaptive selections. Copies are independent files, checked by SHA-256 and FFprobe; a matched but tampered artifact is rejected. Otherwise the original FFmpeg renderer is used. No GPU encoding, lowered resolution, reduced inference or approximated clip boundaries. `--force-render` disables reuse for comparison. `performance.json` records per-policy encoding/reuse and elapsed seconds, and console reports load/base audit, analysis, rendering and final audit timing. Original v420 implementation fingerprint is explicitly accepted for historical jobs; candidate replay and all media checks are still required. The helper fingerprint is frozen for new jobs. No old job is rewritten.

Use `RUN_212_VERIFY_V420_HF1_QUICK_WINDOWS_CMD.cmd` for focused 28-test development checks; use `RUN_208_VERIFY_V420_SOURCE_FRESH_WINDOWS_CMD.cmd` for the complete historical release gate (expected 1116 cumulative tests, Windows pending). The `reuse` command already performs a final full audit; `score-train-job` also audits before scoring. No separate audit is necessary for a routine reuse-and-score run, although standalone audit is always available. Do not confuse focused checks with release verification.

Measured here on a generated 24-second 720p/30fps audio video with four variants, including a matching base and identical adaptive variant: forced rendering 5.952088 s; reuse 3.062984 s; two instead of four encodes. All four complete receipts matched exactly, including MP4 SHA-256; source unchanged. This is a small synthetic rendering-stage measurement only, not a Windows end-to-end speedup. See `docs/V420_HF1_RENDER_TIMING.json`. Actual fresh inference, detector training and native P30 timing are pending; no scientific accuracy gains claimed. 28 v420 and 180 total focused tests passed locally.
