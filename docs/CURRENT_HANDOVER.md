## v0.34.0 — Spatial multiscale recognition

Core project development resumes after the completed v0.33 pilot. Original-video four-view spatial recognition and fixed temporal fusion, 64 anchors per third-batch training video, strict center replay, resumable per-video receipts and paired recognition audit. No compression, downloads, weight updates, development scoring or promotion. RUN_176–179; see docs/V340_SPATIAL_RECOGNITION.md. Native CUDA pending.

# ActionLens v0.25.0 — Bounded batch dataset acquisition

New: noninteractive acquisition of a frozen batch of 3–5 original EPIC videos with separate train/development roles, strict local MD5 and FFprobe validation, staged promotion, resume support, per-video failure reporting, and disk safeguards. Default five: P07/P08/P09 train, P11/P12 development. No original model, existing cohort, or prior outputs changed. Run 137, then 139 5, then 140. Optional 138 locks without downloading. See `docs/V250_BATCH_DATASET_ACQUISITION.md`. Actual network downloads remain unverified until run on Windows.

## v0.18.1 native-Windows source gate hotfix

User installed v0.18.0 successfully but RUN_102 failed **one assertion** in `tests/test_v180_model_improvement.py:187`: the test searched `weights/actionlens_v180` in a Windows filesystem path containing backslashes. The release's actual `candidate_path()` uses `pathlib.Path` correctly; there is no evidence of a misplaced checkpoint or a training failure. v0.18.1 replaces that assertion with path-component comparison and adds a Windows-path regression test. Do not remove/recreate user datasets, original checkpoint, `.venv`, P02-P06 cohort, previous reports or v0.9 highlights. Source and trainer unchanged; no real CUDA fitting accepted as of this checkpoint. Use RUN_109, RUN_103, RUN_104, RUN_105, then optionally RUN_106 and RUN_107 after approval.

## Latest source candidate — v0.18.0

v0.18.0 adds train-only recognition-error atlas and optional head-only TSM fitting, **not yet Windows CUDA accepted**. Preserve v0.17 verified native installation, 532 native-tested unit suite, original checkpoint at `weights/epic100/tsm_rgb.ckpt`, v0.9 highlights, existing train cohort and v0.15/v0.17 experimental reports. Full source suite v0.18 578/578 passed on developer's container. No automatic model promotion. Instructions: `docs/V180_RECOGNITION_IMPROVEMENT_AND_HEAD_FINETUNE.md`.

# ActionLens v0.17 continuation — November 24, 2026

The user has verified v0.16 with 507/507 Windows tests and completed 5 train-split EPIC TSM predictions (P02, P03, P04 TRAIN; P05, P06 DEV). Their v0.15 train/dev run fit successfully and passed the deterministic audit. Across 83 eligible DEV windows, one net correction, mean participant delta joint accuracy +0.009434 and temporal mAP +0.003911; no independent accuracy claim or promotion. v0.17 introduces read-only development evidence verification and three fixed participant-stratified TRAIN-only LOPO ablations to study imbalance and context contribution. Existing media, weights, outputs and reports are protected by the manifest installer. Run RUN_97–RUN_101; verify real Windows. See docs/V170_RESEARCH_DIAGNOSTICS_AND_MODEL_STRATEGIES.md.

# ActionLens v0.16.0 — Current continuation point

The latest Windows-confirmed source baseline is **v0.15.0: 456/456 tests PASS**, research triage audit PASS, and training inventory 0 eligible reports (3+2 participants missing). All Windows v0.9.1 end-to-end CUDA/MP4 and v0.10 label/video evidence is preserved. The v0.16.0 additions are packaged and development-tested only; the user must run `RUN_89` for native Windows acceptance.

Next: `RUN_90` creates a training-only cohort draft from EPIC_100_train; review, `RUN_91` locks 3+2 participants; `RUN_92` inspects missing media; `RUN_93` optionally acquires exactly one original official train video; `RUN_94` runs one full-video official TSM inference; `RUN_95` audits all five results; `RUN_96` freezes v0.15 train/dev manifest. Then train, score, audit with the existing `RUN_85`, `RUN_86`, `RUN_87` launchers. **No P01_11 training and no automatic model promotion**. See `docs/V160_TRAIN_DATA_COHORT_AND_GPU_BATCH.md`.

Original checkpoint checksum `b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c`; official TSM source revision `e8e1a791944305c33adef09a966c51c0dfef0d38`. Current accepted v0.9.1 MP4 length 84.051s, 281 complete EPIC predictions. This is NOT challenge-ready: missing official video-category classifier, independent evaluation and human highlight F1.

---

# ActionLens v0.14.0 — major ML performance statistics and frozen recognition candidate

The v0.9.1 complete EPIC TSM inference and accepted highlights remain the protected baseline.
v0.14 adds detailed recognition-error attribution, class F1, top-5 reachability,
score reliability and selective risk, one frozen model-only top-5 sequence
candidate, plus a participant-grouped future benchmark workflow. NO claimed
improvement without independent unseen participants. See
`docs/V140_ADVANCED_ML_PERFORMANCE.md` and run `RUN_76` through `RUN_80`.

---


## v0.11.0 — EPIC TSM performance statistics

Added 31 regression tests and model-only statistics with class/object frequencies, score distribution, margins and CUDA processing throughput. Optional post-hoc evaluation reports midpoint-aligned verb/noun/action agreement, top-5 joint evidence, macro recall, temporal precision/recall/F1, internal single-video mAP, score-bin reliability and abstention tradeoffs, v0.9 stride vs v0.10 fixed consensus, and highlight coverage. No source media, saved model, v0.9.1 accepted MP4, or v0.10 labeled MP4 is replaced. Outputs: `reports/v110/`. Run 61 then 62, 63, 65, 64. This remains ONE INSPECTED VALIDATION VIDEO; do not claim official challenge accuracy, calibration, or model improvement without an independent multi-video evaluation.

# ActionLens — Current handover, v0.10.0 (22 November 2026)

## Protected Windows baseline

Permanent project: `%USERPROFILE%\Downloads\ActionLens`. User Windows v0.9.1 **237/237** regression tests PASS; full EPIC RGB TSM strict weights-only CUDA inference **281/281** windows PASS for `P01_11` (561.536 sec), generating **168** stride-localized event predictions. Source research commit: `e8e1a791944305c33adef09a966c51c0dfef0d38`. Checkpoint locally hashed SHA-256 `b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c` (not official authenticated). Python 3.12 with PyTorch 2.14.1+cu126 and RTX 4060 CUDA, FFmpeg and FFprobe working. Original EPIC video (1.97 GiB) download checksum verified. Preserve everything.

## Verified v0.9 end-to-end acceptance

- `RUN_49` selects model-only highlights: **83.9803 seconds** out of 84.2304 budget.
- `RUN_50` renders original-footage MP4 with audio, **84.051 seconds encoded**.
- `RUN_51` independent **post-hoc exploratory** action overlap: distinct GT pairs v0.3 **33.77%**, v0.7 **37.66%**, v0.9 **44.16%**. v0.9 internal temporal AP 0.229159 is NOT organizer challenge action mAP.
- `RUN_52`: `V090_ACCEPTANCE: PASS`; `RUN_54`: `COMPLETE_TECHNICAL_LINEAGE_VERIFIED_NOT_CHALLENGE_READY`; evidence audit reported `missing: []`.
- Validation class labels were **not** used to choose highlights. `P01_11` has been inspected, so results are exploratory, not held-out generalization.

## v0.10.0 addition

Create a **model-only, human-reviewable** timeline and **noun/object labels** from the full EPIC inference output. See `docs/V100_ACTION_OBJECT_REVIEW_AND_CAPTIONS.md`. Features: all distinct top-1 predicted noun IDs and official names in JSON/CSV, selected highlight occurrence, provisional video-family vote summary, 1-second model evidence ambiguity flagging, sidecar SRT labels, optional separately burned-in MP4 text labels, independent label reproducibility and exported-duration audit.

**Crucial distinction:** the EPIC TSM model predicts verb/noun classes, **NOT image bounding boxes or complete physical object detection**. No spatial coordinates can be inferred; no boxes are drawn. Provisional video-family label does not replace `UNKNOWN_VIDEO_CATEGORY` in challenge output. v0.9.1 accepted video and model outputs stay unchanged.

## New clean Windows workflow

Install ZIP with `INSTALL_OR_UPDATE_WINDOWS.ps1 -Destination "$env:USERPROFILE\Downloads\ActionLens"` from a fresh extracted release folder. Then in a fresh PowerShell session:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_56_VERIFY_V100_SOURCE_FRESH_WINDOWS_CMD.cmd
& .\RUN_57_GENERATE_ACTION_OBJECT_LABELS_V100_FRESH_WINDOWS_CMD.cmd
& .\RUN_58_OPEN_ACTION_REVIEW_V100_FRESH_WINDOWS_CMD.cmd
& .\RUN_60_AUDIT_ACTION_OBJECT_LABELS_V100_FRESH_WINDOWS_CMD.cmd
# Optional: & .\RUN_59_RENDER_LABELED_MP4_V100_FRESH_WINDOWS_CMD.cmd
# Type LABELS to produce a separate captioned MP4; then RUN_60 again.
```

Always check `$LASTEXITCODE` after any command. New outputs are under `outputs\v100_object_labels`. The `RUN_56` suite is offline-source verification, while `RUN_57`, `RUN_59`, `RUN_60` require the protected Windows media/model/class-vocabulary assets.

## Safety and data separation

The ZIP contains only managed source, launchers, tests, and docs. Installer SHA256-checks every managed file, backs up altered managed code and **does not include or delete** `.venv`, `datasets`, `tools`, `weights`, `outputs`, `reports`, `_state`, `_update_backups`, or local configs. Original video, checkpoint, older output artifacts, and annotations remain in place. No re-download and no GPU rerun needed for v0.10. Read-only class-vocabulary CSVs are not video annotation/GT files.

## Outstanding next steps

Independent unseen video / held-out study; calibrated temporal action localization and detection AP; challenge video-level category via allowed label taxonomy; FPVSum human highlight assessment; optional **independently verified** spatial object detection only if it supports action-aware summaries. Previous attempts and history retained under `docs/HANDOVER.md` and versioned notes.


## ActionLens v0.12.0 — model-only temporal refinement experiments

A protected continuation of the v0.11.0 Windows-verified 294-test baseline.
This release creates two preregistered model-only top-5 temporal fusion
candidates, an honest post-hoc comparison at IoU 0.1–0.5, a reproducibility
audit and a blocked-by-default multi-video evaluation protocol. No TSM weights,
GPU dependencies, source media, original highlights or existing reports are
changed. Full instructions: `docs/V120_TEMPORAL_REFINEMENT_AND_VALIDATION.md`.
This is **not** a demonstrated accuracy gain or official EPIC test score.


# v0.24.0: CPU event consolidation

The completed v0.23 one-second-stride experiments increased mean internal temporal mAP, but false positives increased substantially. This release performs an exploratory CPU-only event-decoding ablation on the three existing dense prediction receipts (P02/P03/P04), with no additional GPU inference or weights updated. All source assets and historical reports are preserved. The original TSM remains the production baseline.

Run 133 (source verification), 134 (freeze), 135 (benchmark), and 136 (recompute/audit) in order. Outputs: `reports/v240/event_consolidation_plan.json` and `reports/v240/event_consolidation_benchmark.json`. Immutable reports reject conflicting overwrites. Freezing revalidates v0.23 receipts; running revalidates the frozen plan, receipt hashes, prior evidence and exact original event reconstruction. Existing local videos and metadata must remain present for provenance checks, but no video decoding occurs.

Three fixed inputs (4s replay, 2s context, Long 60 fusion) times twelve rules = 36 combinations per participant. Rules: unchanged control; event peak confidence floors 0.05/0.10/0.20/0.30; mean event score; mean score plus 0.10 floor; contiguous low-support 0.05/high-seed 0.15 hysteresis; single-window bridge only with agreeing adjacent top-one pairs and supported top-five candidate (>= half top-one confidence and >= 0.01); bridge plus mean score and 0.10 floor; minimum duration 1.5 s; class-aware temporal NMS at IoU 0.30. Rules fixed after earlier exploratory results; thresholds are uncalibrated, not chosen using labels inside decoding. Minimum duration may remove genuine short actions, NMS may be redundant given existing mostly non-overlapping events, and bridges may suppress real changes. Score changes may change ranking and matching. No independent validation or automatic promotion.

Report includes events, internal mAP at IoU 0.1–0.5, matching counts, precision/recall/F1 at IoU 0.3, matched boundary errors, participant-specific delta mAP, pooled count changes and TP count retention ratio (not identity-specific recall). The internal evaluator is not official EPIC benchmark. Compare false positives and retained TP as well as AP, not AP alone. Stop tuning on these three participants after this controlled comparison; next priority new participant evidence. Half-second stride, learned boundaries, and expanded cohort acquisition are not implemented here. No native Windows real-data benchmark is claimed before the owner runs it.

## v0.30.0 — Frozen second-batch CPU evaluation
Reuses the exact nine v0.27 policies on verified P10_01, P13_09, P14_09 (training) and P15_08, P16_01 (fresh development). No GPU, downloads, prompts, training or selection. Locks v290 plan, audit, cache and train coverage hashes; separates roles and uses shared coarse anchors for recognition. Internal macro AP, pooled tIoU .3 event counts, per-video boundary errors and train-only class sparsity diagnostics. Run RUN_159 source gate, RUN_160 freeze, RUN_161 evaluation, RUN_162 audit. Reports in reports/v300. Preserves prior receipts; no overwrite on mismatch. Real-data Windows evaluation pending. EPIC-100 TRAIN footage is not an independent test of pretrained TSM.

## v0.33.0 — Bounded storage and decoding proxy pilot

Preserves all official media, checkpoints, reports and old releases. Requires completed v320 audit. Fixed training videos P22_103 (HEVC) and P24_07 (H.264), 48 evenly spaced complete anchors each, 4/2/1s contexts. Baseline replay must match v320 probabilities within 1e-4 with no top1 or top5-set changes. Silent H.264 proxies: 720p30 CRF22 capped rate 2M, 480p30 CRF24 capped rate 800k. Each encode checks space for original-size cap plus 10 GiB reserve; output cap approximate, metadata must match duration within 0.15 s, expected dimensions, fps and codec. Failed partials preserved; no originals replaced. A completed proxy must have matching SHA-256 and receipt; completed sample predictions can be reused. Interrupted sample inference restarts only that sample set. The pilot measures paired midpoint recognition for fixed original4s, short2s, long70, actual derivative size, encode time and combined decode/inference time. Sparse samples do NOT provide temporal mAP. No development scoring, independent test, promotion, or new weights. No automated cleanup; proxies add storage until originals can be archived separately.

Windows: RUN_173_VERIFY_V330_SOURCE_FRESH_WINDOWS_CMD.cmd, RUN_174_FREEZE_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd, RUN_175_RUN_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd. Output reports/v330/proxy_pilot_result.json.
