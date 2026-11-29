# ActionLens v0.15: training-only reranking and confidence reliability

## Why this release exists

ActionLens v0.14 on the repeatedly inspected EPIC validation video `P01_11` measured joint top-1 agreement 100/213 (46.95%). Of 113 mistakes, 49 contain the true pair in their top five and 64 do not. Its frozen Viterbi decoder reduced agreement to 96/213 and internal temporal mAP from 0.229159 to 0.206032. Thus **no v0.14 decoder promotion is justified**.

v0.15 has two independent deliverables:
1. Immediate **research triage**: deterministic error accounting using already-produced v0.13/v0.14 reports. Requires no model training.
2. **Train-only learning**: a new regularized nine-feature softmax top-five reranker and a five-feature binary top-1 correctness calibrator. Both fit **only from official `EPIC_100_train.csv`** records with completely disjoint participants for training and development. The training weights are small JSON files under protected `weights/actionlens_v150`. Original TSM `.ckpt`, full inference, summaries, outputs, and official scoring are untouched.

These are new source capabilities, **not** new accuracy results on independent videos. We cannot claim the learned method improves mAP before new training videos are actually processed and independently evaluated.

## Immediately runnable Windows workflow

From a fresh PowerShell window:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_81_VERIFY_V150_SOURCE_FRESH_WINDOWS_CMD.cmd
& .\RUN_82_SCAN_TRAINING_READINESS_V150_FRESH_WINDOWS_CMD.cmd
& .\RUN_83_GENERATE_RESEARCH_TRIAGE_V150_FRESH_WINDOWS_CMD.cmd
& .\RUN_84_AUDIT_RESEARCH_TRIAGE_V150_FRESH_WINDOWS_CMD.cmd
& .\RUN_88_OPEN_RESEARCH_TRIAGE_V150_FRESH_WINDOWS_CMD.cmd
```

The scan writes `reports/v150/training_readiness.json`. For now only `P01_11` validation inference may exist: that validation video and its participant are deliberately excluded and the inventory may find **zero** eligible train-split predictions. This is expected and is not a failure of the source or GPU environment.

## How to prepare a REAL training experiment (only when data exists)

1. Acquire/verify the official EPIC-100 training video assets **with explicit appropriate download consent**. Use available training participants; do not use any `P01` participant video or validation annotations as supervised training samples.
2. Run the *existing* `run_epic_tsm_v080.py` inference flow on **at least five separate videos** belonging to at least five participants from the training split; do not overwrite protected predictions. You can inspect `scripts/run_epic_tsm_v080.py --help` for your release's parameters. Each report must be a complete 281-or-other appropriately length-validated full-video TSM result under `outputs/v080_epic_tsm/<video_id>_tsm_windows.json`.
3. Re-run `RUN_82` to inventory available complete reports and obtain each SHA-256.
4. Manually declare at least **3 train participants** and **2 different development participants** in `datasets/manifests/actionlens_v150_locked_protocol.json` (the sample is below). There must be no overlapping video IDs or participant IDs. Every `prediction_sha256` must match the existing complete prediction file. Freeze this manifest before supervised development evaluation. A declaration is an audit record, **not proof** that researchers have not previously seen annotations.
5. Make sure official `datasets/epic_kitchens/annotations_source/EPIC_100_train.csv` and `weights/epic100/tsm_rgb.ckpt` exist with the expected checkpoint hash.
6. After freezing protocol, from `ActionLens` folder:

```powershell
& .\RUN_85_TRAIN_RERANKER_V150_FRESH_WINDOWS_CMD.cmd ".\datasets\manifests\actionlens_v150_locked_protocol.json"
& .\RUN_86_SCORE_DEVELOPMENT_V150_FRESH_WINDOWS_CMD.cmd ".\datasets\manifests\actionlens_v150_locked_protocol.json"
& .\RUN_87_AUDIT_RERANKER_V150_FRESH_WINDOWS_CMD.cmd ".\datasets\manifests\actionlens_v150_locked_protocol.json"
```

The train launcher requires interactive `TRAIN` authorization; development evaluation separately requires `DEV`. Both produce immutable results tagged with the manifest digest. No overwrite, no automatic winner selection. Audit deterministically replays training from the frozen inputs.

### Example (fill with real video ID and SHA256 values)

```json
{
  "protocol": "ACTIONLENS_V150_TRAIN_ONLY_TOP5_RERANKER",
  "annotations": "EPIC_100_train.csv",
  "checkpoint_sha256": "b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c",
  "frozen_before_annotations": true,
  "automatic_promotion": false,
  "train": [
    {"video_id": "P02_01", "participant_id": "P02", "prediction_sha256": "REPLACE_WITH_64_LOWERCASE_HEX"},
    {"video_id": "P03_01", "participant_id": "P03", "prediction_sha256": "REPLACE_WITH_64_LOWERCASE_HEX"},
    {"video_id": "P04_01", "participant_id": "P04", "prediction_sha256": "REPLACE_WITH_64_LOWERCASE_HEX"}
  ],
  "development": [
    {"video_id": "P05_01", "participant_id": "P05", "prediction_sha256": "REPLACE_WITH_64_LOWERCASE_HEX"},
    {"video_id": "P06_01", "participant_id": "P06", "prediction_sha256": "REPLACE_WITH_64_LOWERCASE_HEX"}
  ]
}
```

**Those video IDs are illustrative, not a claim they are usable train-split assets.** Choose real EPIC training IDs and participant IDs shown in your actual metadata, and use genuine prediction file checksums. Do not use the validation set to train.

## Mathematical method and limitations

* Top-5 conditional log-linear reranker: 9 fixed features per candidate (log joint score, original rank and local predicted-pair/verb/noun persistence), 90 fixed full-batch epochs, L2 penalty towards an original-rank prior. Gradients use **only recoverable GT pairs within top-5**; every excluded label is still explicitly counted. A sample-level train loss is not a performance measure.
* Distinct correctness calibrator: sigmoid of 5 model-only predictors, 100 fixed epochs, binary correctness labels from *all eligible training windows* (including pairs absent from top-5). It estimates `P(top1 pair correct | evidence)`, not an EPIC action-class probability. Requires both positive and negative train examples.
* Development evaluation: original-vs-reranked pair agreement, corrected/introduced errors, internal temporal mAP, raw-vs-calibrated Brier and ECE, and participant-grouped means. A development score may improve or worsen; the software never promotes a candidate automatically.
* Final independent test: requires a **separate, previously untouched participant cohort** and predeclared scorer. The `P01_11` dashboard and protocol declarations cannot prove held-out performance.
* Object nouns are action-associated class predictions, not object bounding boxes. Spatial object detection remains a separate possible workstream.

## Source/test gates and preservation

Run `RUN_81` for all accumulated Python tests; local synthetic multi-participant fitting and tamper tests are included. Installer adds managed code only and preserves `datasets`, `tools`, `weights`, `outputs`, `reports`, `_state`, `_update_backups`, and `.venv`. The EPIC TSM checkpoint, original video, accepted v0.9.1 MP4, labeled v0.10 MP4, and v0.14 benchmark are not modified.
