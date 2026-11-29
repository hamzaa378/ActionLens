## v0.34.0 — Spatial multiscale recognition

Core project development resumes after the completed v0.33 pilot. Original-video four-view spatial recognition and fixed temporal fusion, 64 anchors per third-batch training video, strict center replay, resumable per-video receipts and paired recognition audit. No compression, downloads, weight updates, development scoring or promotion. RUN_176–179; see docs/V340_SPATIAL_RECOGNITION.md. Native CUDA pending.

## v0.32.0 — third training-only expansion cache
Native owner logs confirm all five class-selected original videos (P22_103, P30_101, P28_111, P24_07, P21_01) passed move import and MD5/FFprobe audit. RUN_169 source gate, RUN_170 frozen plan and train-only coverage, RUN_171 resumable original TSM CUDA caches, RUN_172 audit. Reuses 4/2/1-second temporal contexts on a 1-second stride; exact v310 plan and receipt, original checkpoint and source commit, independent v320 namespace, and class support projection validation. No download, transcode, deletion, training, development scoring, or promotion. Native CUDA inference pending. See docs/V320_CLASS_CACHE.md.

# ActionLens v0.29.0 — Second batch probability cache and training coverage

Unattended one-second CUDA caches for the verified second acquisition batch, separate v290 output namespace, all three temporal contexts, resumable journals, and train-only annotation coverage across all three cohorts. No new downloads, fitting, development scoring, or promotion. RUN_155–158. See `docs/V290_SECOND_CACHE_AND_COVERAGE.md`. Native inference pending.

# ActionLens v0.28.0 — Second unattended acquisition batch

New: duration/annotation-count qualified selection of 3–5 distinct new participants from official EPIC-100 TRAIN metadata. Separate frozen second-batch plan and report, existing staged verified downloader and disk safeguards. No prompts, training or inference. Run 149, 151 5, 152. Optional 150 5 freezes without download. See `docs/V280_SECOND_BATCH_ACQUISITION.md`.

## v0.19.0 development continuation / native model evidence

v0.18.1 Windows test gate 579/579 passed, native GPU head-only adaptation ran 2 epochs with 96 trimmed clips and saved protected candidate `weights/actionlens_v180/tsm_head_49660e912baca148.pt`. P05/P06 inspected dev result: mean pair agreement -0.116667 and internal mAP -0.063483. **Reject adapted head**; the original TSM remains the accepted production baseline. v0.19 adds a read-only verified failure postmortem and class-diverse train-only LOPO experiment. Run RUN_110–113 first, optionally RUN_114 for each TRAIN participant and RUN_115 audit. No official heldout claims, no P05/P06 tuning, no changes to protected weights/videos/outputs. See `docs/V190_NATIVE_HEAD_FAILURE_AND_CONSERVATIVE_LOPO.md`.

## v0.15.0 train-only ML statistics and reranker checkpoint

Protected baseline: v0.9.1 EPIC TSM 281-window CUDA inference, 84.051s accepted summary, source SHA256 and all later diagnostic outputs. v0.14 Windows passed 392 tests, but the frozen decoder reduced pair agreement 0.469484->0.450704 and internal mAP 0.229159->0.206032 on repeatedly inspected P01_11. v0.15 adds a new disjoint training-only reranker and correctness calibrator, NOT trained on user data yet. Read `docs/V150_TRAIN_ONLY_RECOGNITION_AND_CALIBRATION.md`.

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

# ActionLens continuation handover — v0.6.0, 2026-11-22

## Verified on user's Windows computer

- Installation v0.5.0: `ACTIONLENS_INSTALL: PASS`, copied 16, unchanged 54, backed up 4.
- Python 3.12.0, torch 2.14.1+cu126, torchvision 0.29.1+cu126, NumPy 2.5.4.
- `CUDA_AVAILABLE True`, `GPU NVIDIA GeForce RTX 4060 Laptop GPU`.
- R3D-18 official Kinetics400 checkpoint downloaded and hash verified.
- Eight actual R3D-18 model inference windows 0–18 seconds on P01_11, device CUDA, `PRETRAINED_VIDEO_INFERENCE: PASS (GENERIC KINETICS, NOT EPIC LABELS)`.
- First PyTorch wheel download interrupted after 1.8 of 2.6 GB due DNS failure; subsequent attempt completed; **no current PyTorch installation blocker**.
- Earlier v0.4 Windows 58/58 tests pass; P01_11 GT 148 actions, baseline covered 34, distinct GT pair coverage 33.7662%; this is NOT accuracy. 281 GT-labeled windows, 191 matched.
- Existing original P01_11.MP4 downloaded with official MD5 verification; source 561.536sec / 1920x1080 / 59.94fps; v0.3 baseline selected 84.0sec; encoded 84.067sec.
- Full-video R3D-18 inference has **NOT** yet been verified on Windows. Only 8 windows verified.

## New in v0.6.0, development environment verified only

- Generic Kinetics ranking selects preview intervals only when model report states complete full-video processing. It deliberately outputs `actions: []`, label `UNCLASSIFIED_GENERIC_KINETICS`.
- Direct MP4 preview rendering with protected original footage.
- Independent EPIC-model prediction importer with provenance sidecar, official verb/noun vocabulary validation and confidence-aware selection.
- Official EPIC baseline repository clone/inspect utility and optional, explicitly consented research checkpoint download. No untrusted `.ckpt` deserialization.
- Post-hoc action coverage comparison against frozen v0.3 highlight summary, no GT use during selection.
- v0.6 tests including all previously preserved tests and real FFmpeg MP4 preview smoke run; see RELEASE_NOTES for exact count.

## Installer rules

Always extract the release zip to a NEW release staging folder under Downloads, then run `INSTALL_OR_UPDATE_WINDOWS.ps1 -Destination "$env:USERPROFILE\Downloads\ActionLens"`. Never manually overlay root folder. Installer is SHA256 manifest verified, preserves dataset/media/models/venv/state and creates source backups. Never delete or redownload already verified 1.97 GiB P01_11.

## Immediate commands (fresh PowerShell)

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_24_VERIFY_V060_FOUNDATION_FRESH_WINDOWS_CMD.cmd
```

Next, if desired, `RUN_22_PRETRAINED_FULL_VIDEO_FRESH_WINDOWS_CMD.cmd` (confirm FULL), then `RUN_26_GENERIC_PREVIEW_FRESH_WINDOWS_CMD.cmd`, then `RUN_27_GENERIC_PREVIEW_MP4_FRESH_WINDOWS_CMD.cmd` (confirm RENDER), then `RUN_28_COMPARE_GENERIC_WITH_BASELINE_FRESH_WINDOWS_CMD.cmd`. Run source clone only when pursuing official EPIC research model integration.

## Priority for next release v0.7

1. Isolate official EPIC model dependencies and inspect safe checkpoint compatibility.
2. Implement verified independent verb/noun inference using an EPIC-trained backbone, preserving official ID mapping.
3. Temporal action localization independent of GT boundaries, calibration and NMS.
4. Full-video EPIC model benchmark and comparison with frozen v0.3 and v0.6 previews.
5. FPVSum restricted annotation coverage and honest split-safe evaluation.

## v0.7.0 continuation (2026-11-22)

**Source release:** v0.7.0 adds generic R3D-18 diversity-aware highlight ranking, full 15% budget usage when possible, GT-only post-hoc comparison, EPIC split leakage audit, and passive TSM checkpoint ZIP integrity checks.

**Latest user-verified native checkpoint before this release:** v0.6.0 `RUN_24` 115/115 tests PASS, 281/281 full generic GPU inference windows PASS; generic MP4 export produced 60.06s encoding; baseline-vs-generic post-hoc analysis recorded both GT coverages, but 60s vs 84s is unequal budget. Official TSM source and checkpoint were missing according to `epic_model_source_status.json`.

**Release-package verification:** v0.7.0 139 Python regression tests pass on builder; FFmpeg 20-second smoke export pass. Windows native v0.7.0 not yet verified.

**Permanent Windows project folder:** `%USERPROFILE%\Downloads\ActionLens`. This ZIP's installer keeps original EPIC 1.97 GiB video, old R3D torch checkpoint, venv, data, outputs and reports untouched. The manager backs up changed managed files.

**Next user commands:** run `RUN_30`, then `RUN_31`, `RUN_33` and optionally `RUN_32`; use `RUN_25` and guarded `RUN_29` for separate official model asset acquisition (no EPIC inference claim). More detailed instructions: `docs/V070_BUDGET_PARITY_AND_MODEL_ASSETS.md`.

**Unresolved work:** architecture-specific EPIC RGB TSM runtime/weights-only compatibility, bona fide verb/noun predictions, temporal localization metrics, FPVSum availability/annotation protocol, matched-duration multi-video benchmark, official challenge schema `validate.py` (not supplied).


## v0.9.1 continuation (2026-11-22)

User log confirms full EPIC TSM model inference 281/281 windows CUDA, 168 approximate action intervals; release v0.9 source gate 224/224 PASS. User uploaded a legacy v0.6 external importer summary with `UNKNOWN` label and `EXTERNAL_EPIC_MODEL_OUTPUT_IMPORT_NOT_INFERENCE_VERIFIED` status, not the v0.9 pipeline summary. Do not overwrite or misrepresent it. Current missing user acceptance: `RUN_49`, `RUN_50`, `RUN_51`, `RUN_52`, `RUN_54`. v0.9.1 adds `RUN_53` lineage inspection, `RUN_54` strict audit, `RUN_55` source suite and `reports/v091/` report. Selected clips remain model-prediction-only; validation GT is comparison-only. User has already inspected P01_11 GT, so any result on this video is exploratory. Preserve original EPIC MP4, TSM checkpoint, previous outputs and the Windows venv in all subsequent updates.


## ActionLens v0.12.0 — model-only temporal refinement experiments

A protected continuation of the v0.11.0 Windows-verified 294-test baseline.
This release creates two preregistered model-only top-5 temporal fusion
candidates, an honest post-hoc comparison at IoU 0.1–0.5, a reproducibility
audit and a blocked-by-default multi-video evaluation protocol. No TSM weights,
GPU dependencies, source media, original highlights or existing reports are
changed. Full instructions: `docs/V120_TEMPORAL_REFINEMENT_AND_VALIDATION.md`.
This is **not** a demonstrated accuracy gain or official EPIC test score.

## v0.13.0 — temporal error taxonomy (2026-11-22)

Source base is v0.12.0 (323 regression checks previously passed). Latest user
uploads `P01_11_exploratory_temporal_comparison.json` and
`P01_11_frozen_temporal_experiments.json` show original internal mAP 0.229159,
recall consensus 0.192274, precision consensus 0.162078. Recall-consensus F1
improves at IoU .1/.3 but falls at .5; never tune on P01_11. v0.13 computes
TP/FP/FN diagnostics including duplicate, boundary and pair confusions and
audits the original v0.12 comparison. Scripts RUN_72–75, docs
`V130_TEMPORAL_ERROR_TAXONOMY.md`. No inference weights, protected datasets,
original reports or accepted preview altered. Full Windows acceptance pending.


## v0.20.0: no-update temporal context experiment
See `docs/V200_CONTEXT_DIAGNOSTICS.md`. Run 117, 118, then opt-in 119 P02 and 120. No checkpoint updates, independent test, or automatic promotion.


## v0.21.0 adaptive temporal context
Four frozen exploratory fusion rules on P02/P03/P04, full marginal probability cache, replay all v0.20 methods, no retraining or promotion. See docs/V210_ADAPTIVE_CONTEXT.md.


## v0.22.0 CPU fusion benchmark

See `docs/V220_CPU_FUSION_BENCHMARK.md`. RUN_125 through RUN_128 reuse the completed v0.21 probability caches. Exploratory retrospective policy comparisons only; production TSM unchanged.

## v0.23.0 Dense localization diagnostics

Fixed original 4-second, centered 2-second and Long 60 fusion policies; compare at 2s and 1s stride, optionally 0.5s. Shared prediction anchors reused, only new anchors require CUDA. No weight updates or automatic promotion. See `docs/V230_DENSE_LOCALIZATION.md`.

### v0.27.0 checkpoint
Owner v0.26 Windows log: 771 regression tests PASS, all five caches verified (1334 anchors). v0.27 freezes policies and evidence hashes before annotation scoring. No fitting or selection, no independent test claim. See V270_EXPANDED_EVALUATION.md.

## v0.28.1 — Acquisition throughput and installer hotfix

Installer now requires manifest 0.28.1. RUN_151 5 3 runs up to three distinct video transfers concurrently; use 1 or 2 as second argument for lower concurrency. Existing locks, plan schema (0.28.0), official MD5 checks, staged partials, and free-space guards remain unchanged. Progress lines may interleave. No guaranteed speed increase; remote bandwidth may be shared. RUN_153_EXPORT_BROWSER_LINKS_V281_FRESH_WINDOWS_CMD.cmd writes reports/v280/browser_download_links.html from the frozen plan (default five if not frozen). Save original MP4s with exact names in Downloads, then RUN_154_IMPORT_BROWSER_DOWNLOADS_V281_FRESH_WINDOWS_CMD.cmd (optional first argument folder). Browser originals remain untouched, imports require space for a copy, and the same final audit RUN_152 applies. Browser downloads themselves are outside the CMD disk guard; do not run browser and CMD acquisition for the same files at the same time. No segmented downloader implementation in this hotfix.

## v0.30.0 — Frozen second-batch CPU evaluation
Reuses the exact nine v0.27 policies on verified P10_01, P13_09, P14_09 (training) and P15_08, P16_01 (fresh development). No GPU, downloads, prompts, training or selection. Locks v290 plan, audit, cache and train coverage hashes; separates roles and uses shared coarse anchors for recognition. Internal macro AP, pooled tIoU .3 event counts, per-video boundary errors and train-only class sparsity diagnostics. Run RUN_159 source gate, RUN_160 freeze, RUN_161 evaluation, RUN_162 audit. Reports in reports/v300. Preserves prior receipts; no overwrite on mismatch. Real-data Windows evaluation pending. EPIC-100 TRAIN footage is not an independent test of pretrained TSM.

## v0.31.0
See V310_CLASS_BATCH.md. Preserve v0.30 verified evidence; new acquisition is training-only.

## v0.33.0 — Bounded storage and decoding proxy pilot

Preserves all official media, checkpoints, reports and old releases. Requires completed v320 audit. Fixed training videos P22_103 (HEVC) and P24_07 (H.264), 48 evenly spaced complete anchors each, 4/2/1s contexts. Baseline replay must match v320 probabilities within 1e-4 with no top1 or top5-set changes. Silent H.264 proxies: 720p30 CRF22 capped rate 2M, 480p30 CRF24 capped rate 800k. Each encode checks space for original-size cap plus 10 GiB reserve; output cap approximate, metadata must match duration within 0.15 s, expected dimensions, fps and codec. Failed partials preserved; no originals replaced. A completed proxy must have matching SHA-256 and receipt; completed sample predictions can be reused. Interrupted sample inference restarts only that sample set. The pilot measures paired midpoint recognition for fixed original4s, short2s, long70, actual derivative size, encode time and combined decode/inference time. Sparse samples do NOT provide temporal mAP. No development scoring, independent test, promotion, or new weights. No automated cleanup; proxies add storage until originals can be archived separately.

Windows: RUN_173_VERIFY_V330_SOURCE_FRESH_WINDOWS_CMD.cmd, RUN_174_FREEZE_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd, RUN_175_RUN_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd. Output reports/v330/proxy_pilot_result.json.
