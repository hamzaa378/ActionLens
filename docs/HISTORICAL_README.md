# v0.46.0 — Guarded perception and accelerated export

See [v0.46 research guide](docs/V460_GUARDED_PERCEPTION.md) for the new launchers, native acceptance, model provisioning, and limitations. Historical defaults and earlier source modules are unchanged.

## v0.41.0 HF1 — Windows file URI compatibility

Normalizes review media paths to absolute paths before URI conversion; uses a portable temporary-directory fixture and adds relative/rooted path URI regression coverage. Native Windows re-verification pending. Release schema and version remain 0.41.0; no research algorithm or model change.

# v0.41.0 — Semantic Activity Review

New task-aware selector, participant-held-out bin calibration diagnostics, common-timeline comparison, editable summary intervals, sampled tracking overlays and chronological activity exports. See [v0.41 documentation](docs/V410_SEMANTIC_ACTIVITY_REVIEW.md). Native v0.41 evaluation and GUI acceptance pending; no automatic promotion. Historical source remains intact.

# ActionLens v0.36.0 — Dense interaction-proxy timeline and budgeted summary

Dense center-cache continuity candidate, original-frame lower-region motion evidence, event consolidation, internal temporal detection diagnostics, 15% duration-budget plans and opt-in local MP4 rendering. No hand detector, no promotion or new weights. Native run pending. RUN_184–188; see [guide](docs/V360_DENSE_INTERACTION_PROXY_AND_SUMMARY.md).

# ActionLens v0.35.0 — Adaptive spatial recognition (Stage A + B)

Integrated confidence-aware spatial routing, participant-disjoint paired scoring, class-level error atlas, estimated compute accounting, and searchable local clip review. Reuses frozen v0.34 receipts without retraining or new GPU inference. Current reference remains `center_long70`; native Stage B evaluation pending. RUN_180–183; see [Stage B documentation](docs/V350_ADAPTIVE_SPATIAL_STAGE_B.md). Historical sections below are retained as release history.

## v0.34.0 — Spatial multiscale recognition

Core project development resumes after the completed v0.33 pilot. Original-video four-view spatial recognition and fixed temporal fusion, 64 anchors per third-batch training video, strict center replay, resumable per-video receipts and paired recognition audit. No compression, downloads, weight updates, development scoring or promotion. RUN_176–179; see docs/V340_SPATIAL_RECOGNITION.md. Native CUDA pending.

## v0.32.0 — third training-only expansion cache
Native owner logs confirm all five class-selected original videos (P22_103, P30_101, P28_111, P24_07, P21_01) passed move import and MD5/FFprobe audit. RUN_169 source gate, RUN_170 frozen plan and train-only coverage, RUN_171 resumable original TSM CUDA caches, RUN_172 audit. Reuses 4/2/1-second temporal contexts on a 1-second stride; exact v310 plan and receipt, original checkpoint and source commit, independent v320 namespace, and class support projection validation. No download, transcode, deletion, training, development scoring, or promotion. Native CUDA inference pending. See docs/V320_CLASS_CACHE.md.

# ActionLens v0.29.0 — Second batch probability cache and training coverage

Unattended one-second CUDA caches for the verified second acquisition batch, separate v290 output namespace, all three temporal contexts, resumable journals, and train-only annotation coverage across all three cohorts. No new downloads, fitting, development scoring, or promotion. RUN_155–158. See `docs/V290_SECOND_CACHE_AND_COVERAGE.md`. Native inference pending.

# ActionLens v0.28.0 — Second unattended acquisition batch

New: duration/annotation-count qualified selection of 3–5 distinct new participants from official EPIC-100 TRAIN metadata. Separate frozen second-batch plan and report, existing staged verified downloader and disk safeguards. No prompts, training or inference. Run 149, 151 5, 152. Optional 150 5 freezes without download. See `docs/V280_SECOND_BATCH_ACQUISITION.md`.

# ActionLens v0.25.0 — Bounded batch dataset acquisition

New: noninteractive acquisition of a frozen batch of 3–5 original EPIC videos with separate train/development roles, strict local MD5 and FFprobe validation, staged promotion, resume support, per-video failure reporting, and disk safeguards. Default five: P07/P08/P09 train, P11/P12 development. No original model, existing cohort, or prior outputs changed. Run 137, then 139 5, then 140. Optional 138 locks without downloading. See `docs/V250_BATCH_DATASET_ACQUISITION.md`. Actual network downloads remain unverified until run on Windows.

# ActionLens v0.19.0 — Native TSM failure diagnosis and conservative TRAIN-only LOPO

**Important:** v0.18.1 native head adaptation completed on the user's Windows CUDA GPU but **worsened** joint-pair agreement by 0.116667 and internal temporal mAP by 0.063483 (equal-participant means on inspected P05/P06). The pretrained official TSM remains production baseline. v0.19 adds a read-only head-failure audit, class/sampling coverage report, and opt-in P02/P03/P04 train-only leave-one-participant-out conservative adaptation. No candidate is promoted. Run `RUN_110` followed by `RUN_111`, `RUN_112`, `RUN_113`; optional `RUN_114 P02|P03|P04`, then `RUN_115`. See `docs/V190_NATIVE_HEAD_FAILURE_AND_CONSERVATIVE_LOPO.md`. All datasets, weights, media, and historic reports are preserved.

# ActionLens v0.18.1 — Train-only recognition diagnosis and guarded TSM head experiment

Native Windows v0.18.0 installed but its source gate failed one OS-specific path-string assertion. v0.18.1 fixes that test without modifying inference or training source. The original protected checkpoint is still the production baseline; native GPU fine-tuning is unverified. Retain original TSM weights and accepted highlight until independent evaluation establishes meaningful gains.

Read `docs/V180_RECOGNITION_IMPROVEMENT_AND_HEAD_FINETUNE.md` for instructions and explicit CUDA authorizations. Start by installing, `RUN_102_VERIFY_V180_SOURCE_FRESH_WINDOWS_CMD.cmd`, `RUN_103_TRAIN_ONLY_ERROR_ATLAS_V180_FRESH_WINDOWS_CMD.cmd`, `RUN_104_FREEZE_HEAD_PLAN_V180_FRESH_WINDOWS_CMD.cmd` and `RUN_105_AUDIT_HEAD_PLAN_V180_FRESH_WINDOWS_CMD.cmd`. Training and dev evaluation are **opt-in only**.

# ActionLens v0.17.0 — Model diagnostics and train-only ablations

The v0.15 real-data reranker was trained on P02/P03/P04 and tested on P05/P06, with only one additional correct joint action among 83 eligible windows; its improvement is too small for promotion. v0.17 preserves the original model and adds a frozen development review plus three train-only leave-one-participant-out ablations, no extra downloads/GPU and no development-data fitting. Run `RUN_97` through `RUN_101`. See `docs/V170_RESEARCH_DIAGNOSTICS_AND_MODEL_STRATEGIES.md`.

# ActionLens v0.16.0 — Official train cohort, opt-in media and GPU batch preparation

- New participant-disjoint five-video train/dev cohort planner using only **official EPIC_100_train video and participant metadata**, prioritizing existing local footage, with explicit cohort lock *before* inference. The repeatedly inspected `P01` participant is excluded. Optional train/validation ID overlap guard.
- New consent-gated official downloader for **one** potentially large training video at a time, and separately consent-gated one-video full EPIC TSM GPU inference reusing the strict checkpoint and resumable journal.
- New audits pin checkpoint SHA256, pinned official TSM Git revision, 8-frame RGB preprocessing, 4s/2s temporal windows and complete reports; reject tampering, partial inference, cross-split leakage or unwanted overwrites.
- Freeze five validated reports into the already-tested v0.15 train-only protocol; existing reranker training/dev/audit launchers remain unchanged. No real training or model improvement claimed until data is collected and runs complete.
- 51 additional tests over previous 456 (507 total expected). Source ZIP contains no original video, PyTorch packages or trained checkpoints. See `docs/V160_TRAIN_DATA_COHORT_AND_GPU_BATCH.md` and launchers `RUN_89`–`RUN_96`.

# ActionLens v0.15.0

**New:** training-only top-five recognition reranker and binary top-1 correctness calibrator, participant-disjoint train/development protocol, model-only inventory, and reproducible P01_11 error-budget dashboard. All original TSM weights and accepted summaries remain protected. See [v0.15 training and evaluation guide](docs/V150_TRAIN_ONLY_RECOGNITION_AND_CALIBRATION.md).

# ActionLens v0.14.0 — major ML performance statistics and frozen recognition candidate

The v0.9.1 complete EPIC TSM inference and accepted highlights remain the protected baseline.
v0.14 adds detailed recognition-error attribution, class F1, top-5 reachability,
score reliability and selective risk, one frozen model-only top-5 sequence
candidate, plus a participant-grouped future benchmark workflow. NO claimed
improvement without independent unseen participants. See
`docs/V140_ADVANCED_ML_PERFORMANCE.md` and run `RUN_76` through `RUN_80`.

---

# ActionLens — Action-Aware First-Person Video Summarization

**Version v0.11.0**, installed incrementally into `%USERPROFILE%\Downloads\ActionLens` on Windows.

ActionLens uses pretrained EPIC-KITCHENS-100 RGB TSM verb+noun predictions to select approximately 15% of original first-person footage and create a short MP4 highlight. It retains the complete prediction evidence, independent post-hoc evaluation, and exact source/checkpoint lineage.

## Verified baseline

v0.9.1 user Windows acceptance: **281/281** EPIC TSM CUDA windows, **168** approximate predicted events, final **84.051-second** MP4 from a **561.536-second** video, and `COMPLETE_TECHNICAL_LINEAGE_VERIFIED_NOT_CHALLENGE_READY`. The model uses `torch.load(weights_only=True)` and strict state loading with the pinned official research implementation. The user's original datasets and checkpoint are never shipped in the source ZIP.

## v0.10.0: label model-predicted action objects

The EPIC model's noun labels are shown as `Action: wash | Object: plate`, etc. Outputs include **all distinct top-1 model-predicted nouns** with occurrence counts, average model scores and coverage inside highlights; a browsable offline timeline; ambiguity diagnostics; a `.srt` subtitle track; and optional separately labeled MP4. **These are NOT spatial object detections or bounding boxes**. The original accepted v0.9 MP4 is untouched.

A provisional video activity family is an *untrained human-review hypothesis*, not an official challenge label. FPVSum F1 and independent multi-video benchmark remain pending.

## v0.11.0: model-performance statistics and validity checks

New read-only statistical evaluation compares model-output confidence, temporal consistency, clip-level verb/noun/pair agreement, class-aware temporal precision/recall/F1, error distributions, selective-prediction coverage, and prior highlight coverage. It **does not retrain** the EPIC TSM model or turn score averages into accuracy. The post-hoc metrics use the repeatedly inspected `P01_11` validation video and cannot establish generalization. A standalone offline HTML/SVG performance dashboard is produced under `reports/v110`. See `docs/V110_MODEL_PERFORMANCE_AND_EVALUATION.md`.

## Quick use on an installed Windows project

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_56_VERIFY_V100_SOURCE_FRESH_WINDOWS_CMD.cmd
& .\RUN_57_GENERATE_ACTION_OBJECT_LABELS_V100_FRESH_WINDOWS_CMD.cmd
& .\RUN_58_OPEN_ACTION_REVIEW_V100_FRESH_WINDOWS_CMD.cmd
& .\RUN_60_AUDIT_ACTION_OBJECT_LABELS_V100_FRESH_WINDOWS_CMD.cmd
# Optional labeled video: & .\RUN_59_RENDER_LABELED_MP4_V100_FRESH_WINDOWS_CMD.cmd
```

Run each command separately and check its exit code. Details: `docs/V100_ACTION_OBJECT_REVIEW_AND_CAPTIONS.md`, `docs/CURRENT_HANDOVER.md`.

## Safe updates

Always extract the ZIP into a distinct staging folder and run `INSTALL_OR_UPDATE_WINDOWS.ps1` targeting the **existing permanent folder**. Managed files have SHA256 verification and backups. `.venv`, `datasets`, `tools`, `weights`, `outputs`, `reports`, `_state` and `_update_backups` are protected. Do not overwrite the project folder manually.

## Statistics (v0.11.0)

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_61_VERIFY_V110_SOURCE_FRESH_WINDOWS_CMD.cmd
& .\RUN_62_MODEL_ONLY_STATISTICS_V110_FRESH_WINDOWS_CMD.cmd
& .\RUN_63_POSTHOC_MODEL_EVALUATION_V110_FRESH_WINDOWS_CMD.cmd
& .\RUN_65_AUDIT_MODEL_STATISTICS_V110_FRESH_WINDOWS_CMD.cmd
& .\RUN_64_OPEN_PERFORMANCE_DASHBOARD_V110_FRESH_WINDOWS_CMD.cmd
```


## ActionLens v0.12.0 — model-only temporal refinement experiments

A protected continuation of the v0.11.0 Windows-verified 294-test baseline.
This release creates two preregistered model-only top-5 temporal fusion
candidates, an honest post-hoc comparison at IoU 0.1–0.5, a reproducibility
audit and a blocked-by-default multi-video evaluation protocol. No TSM weights,
GPU dependencies, source media, original highlights or existing reports are
changed. Full instructions: `docs/V120_TEMPORAL_REFINEMENT_AND_VALIDATION.md`.
This is **not** a demonstrated accuracy gain or official EPIC test score.

### v0.13.0: post-hoc temporal error audit

After completing the existing v0.12 frozen comparisons, run `RUN_72`, `RUN_73`,
`RUN_74`, `RUN_75` from the permanent Windows project folder. These commands
produce a read-only **exploratory** error taxonomy and offline HTML dashboard
in `reports/v130/`. Do not treat these results as a new benchmark or a
validated temporal model improvement. See `docs/V130_TEMPORAL_ERROR_TAXONOMY.md`.


## v0.20.0: no-update temporal context experiment
See `docs/V200_CONTEXT_DIAGNOSTICS.md`. Run 117, 118, then opt-in 119 P02 and 120. No checkpoint updates, independent test, or automatic promotion.


## v0.21.0 adaptive temporal context
Four frozen exploratory fusion rules on P02/P03/P04, full marginal probability cache, replay all v0.20 methods, no retraining or promotion. See docs/V210_ADAPTIVE_CONTEXT.md.


## v0.22.0 CPU fusion benchmark

See `docs/V220_CPU_FUSION_BENCHMARK.md`. RUN_125 through RUN_128 reuse the completed v0.21 probability caches. Exploratory retrospective policy comparisons only; production TSM unchanged.

## v0.23.0 Dense localization diagnostics

Fixed original 4-second, centered 2-second and Long 60 fusion policies; compare at 2s and 1s stride, optionally 0.5s. Shared prediction anchors reused, only new anchors require CUDA. No weight updates or automatic promotion. See `docs/V230_DENSE_LOCALIZATION.md`.


# v0.24.0: CPU event consolidation

The completed v0.23 one-second-stride experiments increased mean internal temporal mAP, but false positives increased substantially. This release performs an exploratory CPU-only event-decoding ablation on the three existing dense prediction receipts (P02/P03/P04), with no additional GPU inference or weights updated. All source assets and historical reports are preserved. The original TSM remains the production baseline.

Run 133 (source verification), 134 (freeze), 135 (benchmark), and 136 (recompute/audit) in order. Outputs: `reports/v240/event_consolidation_plan.json` and `reports/v240/event_consolidation_benchmark.json`. Immutable reports reject conflicting overwrites. Freezing revalidates v0.23 receipts; running revalidates the frozen plan, receipt hashes, prior evidence and exact original event reconstruction. Existing local videos and metadata must remain present for provenance checks, but no video decoding occurs.

Three fixed inputs (4s replay, 2s context, Long 60 fusion) times twelve rules = 36 combinations per participant. Rules: unchanged control; event peak confidence floors 0.05/0.10/0.20/0.30; mean event score; mean score plus 0.10 floor; contiguous low-support 0.05/high-seed 0.15 hysteresis; single-window bridge only with agreeing adjacent top-one pairs and supported top-five candidate (>= half top-one confidence and >= 0.01); bridge plus mean score and 0.10 floor; minimum duration 1.5 s; class-aware temporal NMS at IoU 0.30. Rules fixed after earlier exploratory results; thresholds are uncalibrated, not chosen using labels inside decoding. Minimum duration may remove genuine short actions, NMS may be redundant given existing mostly non-overlapping events, and bridges may suppress real changes. Score changes may change ranking and matching. No independent validation or automatic promotion.

Report includes events, internal mAP at IoU 0.1–0.5, matching counts, precision/recall/F1 at IoU 0.3, matched boundary errors, participant-specific delta mAP, pooled count changes and TP count retention ratio (not identity-specific recall). The internal evaluator is not official EPIC benchmark. Compare false positives and retained TP as well as AP, not AP alone. Stop tuning on these three participants after this controlled comparison; next priority new participant evidence. Half-second stride, learned boundaries, and expanded cohort acquisition are not implemented here. No native Windows real-data benchmark is claimed before the owner runs it.

## v0.26.0 — Unattended expansion probability cache
- Rechecks the five-video v0.25 acquisition plan and receipts against official MD5, SHA-256 and FFprobe, and checks the original TSM checkpoint hash.
- Locks three training and two new-development roles; no labels scored.
- Runs original pinned CUDA TSM once loaded, at one-second stride and centered four-, two- and one-second inputs. Saves 97 verb and 300 noun probabilities per scale.
- Atomic per-video journals every 25 anchors; resumes partial caches, validates and skips completed caches, continues other videos after recoverable errors.
- Audit revalidates source assets, cache identity, coverage, normalized probabilities and content hashes without rerunning inference. Cache hashes detect accidental modification, not adversarial forgery.
- No prompts, downloads, weight changes or model promotion. New development footage is from EPIC-100 training; not an independent test of the original model.
- Windows: RUN_141 source verification, RUN_142 freeze (optional; auto-freezes in RUN_143), RUN_143 batch inference, RUN_144 audit. Run only one batch at a time.
- If process killed, a stale shared v250 acquisition lock may remain; verify no acquisition/inference process is active before removing it.
- Native CUDA and real-cache evaluation pending. This release does not score labels or train models.

## v0.27.0 — Frozen expanded-cohort CPU evaluation
Nine fixed policies on the five verified v0.26 caches, with no GPU, downloads, fitting, or automatic promotion. Freeze before reading action labels. Separate additional_train and new_development summaries; no selection between them. Recognition comparisons use identical coarse anchors, dense recognition separately descriptive; event decoding at native policy stride. Run RUN_145 source gate, RUN_146 freeze, RUN_147 evaluate, RUN_148 reproducibility audit. The new development participants belong to EPIC-100 TRAIN, not an independent test of pretrained TSM. See docs/V270_EXPANDED_EVALUATION.md.

## v0.28.1 — Acquisition throughput and installer hotfix

Installer now requires manifest 0.28.1. RUN_151 5 3 runs up to three distinct video transfers concurrently; use 1 or 2 as second argument for lower concurrency. Existing locks, plan schema (0.28.0), official MD5 checks, staged partials, and free-space guards remain unchanged. Progress lines may interleave. No guaranteed speed increase; remote bandwidth may be shared. RUN_153_EXPORT_BROWSER_LINKS_V281_FRESH_WINDOWS_CMD.cmd writes reports/v280/browser_download_links.html from the frozen plan (default five if not frozen). Save original MP4s with exact names in Downloads, then RUN_154_IMPORT_BROWSER_DOWNLOADS_V281_FRESH_WINDOWS_CMD.cmd (optional first argument folder). Browser originals remain untouched, imports require space for a copy, and the same final audit RUN_152 applies. Browser downloads themselves are outside the CMD disk guard; do not run browser and CMD acquisition for the same files at the same time. No segmented downloader implementation in this hotfix.

## v0.30.0 — Frozen second-batch CPU evaluation
Reuses the exact nine v0.27 policies on verified P10_01, P13_09, P14_09 (training) and P15_08, P16_01 (fresh development). No GPU, downloads, prompts, training or selection. Locks v290 plan, audit, cache and train coverage hashes; separates roles and uses shared coarse anchors for recognition. Internal macro AP, pooled tIoU .3 event counts, per-video boundary errors and train-only class sparsity diagnostics. Run RUN_159 source gate, RUN_160 freeze, RUN_161 evaluation, RUN_162 audit. Reports in reports/v300. Preserves prior receipts; no overwrite on mismatch. Real-data Windows evaluation pending. EPIC-100 TRAIN footage is not an independent test of pretrained TSM.

## v0.31.0
Class-aware training-only third batch, browser and parallel acquisition. See docs/V310_CLASS_BATCH.md.

## v0.33.0 — Bounded storage and decoding proxy pilot

Preserves all official media, checkpoints, reports and old releases. Requires completed v320 audit. Fixed training videos P22_103 (HEVC) and P24_07 (H.264), 48 evenly spaced complete anchors each, 4/2/1s contexts. Baseline replay must match v320 probabilities within 1e-4 with no top1 or top5-set changes. Silent H.264 proxies: 720p30 CRF22 capped rate 2M, 480p30 CRF24 capped rate 800k. Each encode checks space for original-size cap plus 10 GiB reserve; output cap approximate, metadata must match duration within 0.15 s, expected dimensions, fps and codec. Failed partials preserved; no originals replaced. A completed proxy must have matching SHA-256 and receipt; completed sample predictions can be reused. Interrupted sample inference restarts only that sample set. The pilot measures paired midpoint recognition for fixed original4s, short2s, long70, actual derivative size, encode time and combined decode/inference time. Sparse samples do NOT provide temporal mAP. No development scoring, independent test, promotion, or new weights. No automated cleanup; proxies add storage until originals can be archived separately.

Windows: RUN_173_VERIFY_V330_SOURCE_FRESH_WINDOWS_CMD.cmd, RUN_174_FREEZE_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd, RUN_175_RUN_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd. Output reports/v330/proxy_pilot_result.json.

## v0.37.0: Hand/object proximity and audio-aware preview

See [v0.37 experimental workflow](docs/V370_HAND_OBJECT_PROXIMITY.md). Uses an isolated CPU detector environment and preserves v0.36 reference; native detector experiment pending.

## v0.38.0 coherent semantic summary experiment

See `docs/V380_COHERENT_SEMANTIC_SUMMARY.md` for the four new policies, frozen replay, audio-aware duration cap and research limitations.

## v0.39.0 — Local custom video workflow
See [custom video and quality-aware summaries](docs/V390_CUSTOM_VIDEO.md). Four comparison policies; fixed 15% strict audio-aware renderer; label-free custom inference with separate resumable job outputs. No automatic promotion.


## v0.40.0 — Semantic intelligence and video studio

Additive local candidate: bounded translation compensation, one-to-one gap-aware object association, confidence-constrained temporal and boundary refinement, multi-objective selection with 5–30% configurable budget, strict audio rendering, audited cache reuse, Tkinter studio, multi-video comparison, blinded review packs and rating ingestion, training-only paired experiment and holdout preparation. Reference retained. No weight updates, automatic promotion, independent scoring or GitHub publication. See `docs/V400_INTELLIGENCE_STUDIO.md`.


## v0.42.0 — Recognition research and unified Studio

Additive development candidate: opt-in local Faster R-CNN kitchen detector training, geometry-based contact classifier, constrained cached action reranking, adaptive summary guards, one-command fresh/reuse processing, interval normalization, guarded training/validation and human-overlap diagnostics. Reference retained; no automatic promotion, domain checkpoint, official benchmark score or new model download. See `docs/V420_RECOGNITION_RESEARCH.md`.

### v0.42.0 HF1: verified rendering reuse

Exact source/ratio/interval matching avoids duplicate variant encoding without changing model predictions or selected intervals. The original encoder is used for cache misses. See `docs/V420_RECOGNITION_RESEARCH.md` and `docs/V420_HF1_RENDER_TIMING.json`. `RUN_212_VERIFY_V420_HF1_QUICK_WINDOWS_CMD.cmd` is a focused developer gate; native full verification remains pending.


## v0.43.0 — Performance and verb-aware semantic Studio

Plan-only review, cross-version verified MP4 reuse, per-variant resumable rendering, verb-aware task policy, five-video cached training benchmark, opt-in single-pass and FP32 batch diagnostics. Existing functional source retained. Portable focused regression passed (200 tests: 180 previous and 20 new); Windows acceptance, full cohort and scientific validation pending. See `docs/V430_PERFORMANCE_AND_SEMANTICS.md`.


## v0.44.0 — Direct perception and hybrid semantic research

Direct fresh planning without intermediate renders, persistent exact crop/perception cache, six policies including experimental hybrid_task, separate bounded boundary candidate, shared-decode equivalence and optional encoder quality studies, plan-only evaluation and blinded preview ratings. Local OWLv2 frame-pack adapter and external contact evidence contract remain experimental. Sequential FP32, original encoder and reference remain defaults. See `docs/V440_HIGH_PERFORMANCE_PERCEPTION.md` for commands and limitations. Portable 21 new and 200 previous focused tests passed; native verification pending.

## v0.45 research extension

Additive sequence-level recognition, per-video resumable benchmark, explicit Pareto diagnostics, source-bound pinned OWLv2 experiment, phase-corrected decode probe, hardware preflight and reversible optional user GPU environment setup. See [v0.45 research and GPU setup](docs/V450_RECOGNITION_GPU_RESEARCH.md). Production policies and historical outputs unchanged. Native v0.45 acceptance and pretrained model inference pending.

## v0.47 cache-first recognition research
See docs/V470_CACHE_FIRST_RESEARCH.md. Default next experiment uses existing caches; no video or neural reruns.

## v0.48: Cache-only learned recognition
Run `RUN_229_VERIFY_V480_QUICK_WINDOWS_CMD.cmd` then `RUN_230_LEARNED_RESEARCH_V480_WINDOWS.ps1`. See `docs/V480_LEARNED_RECOGNITION.md`. Nested participant-disjoint development CV on the five verified historical caches, with oracle/error analysis and train-only calibration; no new video/model execution, no automatic promotion.

## v0.49: Advanced cache-only recognition
Run `RUN_231_VERIFY_V490_QUICK_WINDOWS_CMD.cmd` then `RUN_232_ADVANCED_RESEARCH_V490_WINDOWS.ps1`. See `docs/V490_ADVANCED_RECOGNITION.md`. Nonlinear, balanced, neural, boosted, factorized and sequence reranking; nested multi-objective selection, reusable features and train-subset memoization. No new GPU inference or automatic promotion.
