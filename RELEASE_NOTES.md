# v0.50.0 — Consolidated research publication

Source base: v0.50D HF2 (variable-width EPIC identifiers), with 32 explicitly retired legacy desktop files/launchers omitted. The production recognition path is unchanged. This is a publication snapshot, not a Windows installer. See [research findings](research/findings/README.md), [results](research/RESULTS_V050.md), [reproduction](REPRODUCIBILITY.md), and [retirement manifest](research/reproduction/retired_legacy_files.json). Native A/B/C/D experiments completed; full cumulative native regression and human validation are outstanding. Historical notes below describe their original release-time status, not current acceptance.

---

# v0.50.0-d — Staged project-held-out validation

See [v0.50D validation guide](docs/V500D_HELDOUT_VALIDATION.md). Read-only local inventory, reviewed cohort freeze, final factorized fitting, separately authorized resumable prediction, immutable scoring, exact-budget summary evaluation and optional blind review. Backbone exposure is unverified; no independent-test or automatic-promotion claim. Native validation pending.

# v0.50.0-a - Temporal neural recognition research

See [the v0.50A research guide](docs/V500A_TEMPORAL_RECOGNITION.md). Cache-only temporal CNN and local attention, full-vocabulary factorized learning, bounded CPU training, nested development CV and frozen model evidence. Native scoring pending; production defaults unchanged.

# v0.46.0 — Guarded perception and accelerated export

See [v0.46 research guide](docs/V460_GUARDED_PERCEPTION.md) for the new launchers, native acceptance, model provisioning, and limitations. Historical defaults and earlier source modules are unchanged.

## v0.41.0 HF1 — Windows file URI compatibility

Normalizes review media paths to absolute paths before URI conversion; uses a portable temporary-directory fixture and adds relative/rooted path URI regression coverage. Native Windows re-verification pending. Release schema and version remain 0.41.0; no research algorithm or model change.

# v0.41.0 — Semantic Activity Review

New task-aware selector, participant-held-out bin calibration diagnostics, common-timeline comparison, editable summary intervals, sampled tracking overlays and chronological activity exports. See [v0.41 documentation](docs/V410_SEMANTIC_ACTIVITY_REVIEW.md). Native v0.41 evaluation and GUI acceptance pending; no automatic promotion. Historical source remains intact.

# v0.36.0 — dense interaction-proxy timeline and summary preview

Cumulative v0.35 research baseline. New exploratory dense recognition continuity, motion evidence, temporal AP, summary budget and optional silent MP4. No protected evaluation scoring, new weights or promotion. Native execution pending.

# v0.35.0 Stage A + B (2026-11-29)

Cumulative source release from exact v0.34.0. Includes verified Stage A diagnostics and new adaptive spatial diagnostics, training-only paired experiments, immutable reports, searchable local review, publication aggregate export. No policy promotion or model updates. Native Stage B results pending. See docs/V350_ADAPTIVE_SPATIAL_STAGE_B.md.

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

## v0.19.0 — Read-only native head failure postmortem, class coverage and conservative train-only LOPO (2026-11-24)

Real Windows v0.18.1 head-only training succeeded but **failed** the two inspected development participants (mean pair agreement delta -0.116667; internal temporal mAP -0.063483). The official TSM stays protected and the candidate remains unpromoted. Adds source-hash-verified immutable postmortem, diverse-class coverage audit of the original 96 clips, a larger deterministic up-to-96-per-video plan, an opt-in one-epoch low-LR label-smoothed anchored head experiment on **P02/P03/P04 train-only leave-one-participant-out folds**, and per-fold reproducibility receipts. The new native GPU LOPO path needs Windows acceptance; no new recognition gain is claimed. P05/P06 labels must never be used for tuning. See `docs/V190_NATIVE_HEAD_FAILURE_AND_CONSERVATIVE_LOPO.md` and `RUN_110`–`RUN_116`.

## v0.18.1 — Windows regression hotfix (2026-11-24)

- Fix `test_33_candidate_paths_not_base_checkpoint` to compare `Path.parts` instead of a POSIX-only slash substring. Original Windows error was `\\` versus `/` in the file path, **not a checkpoint placement or model-training fault**.
- Add a Windows-path compatibility regression (`test_33b`) that also runs under Linux.
- No changes to `src/actionlens/`, strict pretrained checkpoint loading, trained candidate paths, data protocols, pretrained weights, accepted videos, or existing reports.
- Retain the v0.18 train-only atlas, immutable TSM head plan and optional separate native CUDA experiment. The model has not been trained or shown to improve in this hotfix.
- Run the new `RUN_109_VERIFY_V181_WINDOWS_HOTFIX_FRESH_WINDOWS_CMD.cmd`, then existing `RUN_103` through `RUN_108` as applicable.
- Source tests are development-verified; Windows acceptance and actual GPU training pending.

## v0.18.0 — Supervised recognition diagnostics and guarded native classifier-head experiment (2026-11-24)

- Native Windows v0.17 installed and verified 532/532 tests, and training-only LOPO audited. Across P02/P03/P04 the best rerankers corrected only one window and did not improve mean participant-level temporal mAP.
- Add training-only verb/noun/joint confusion and out-of-top-five error atlas, per-participant error accounting, action-duration and confidence-stratified diagnostics, locally browsable dashboard.
- Add immutable, SHA-pinned head-only TSM training plan from P02/P03/P04 official training annotations: 2 epochs, 32 clips/video cap, final 397-way classifier only; never alter original official checkpoint, cached predictions or accepted MP4.
- Optional explicit CUDA fine-tuning uses official strictly-loaded pretrained TSM. Native Windows GPU execution has NOT yet been accepted.
- Optional one-shot P05/P06 development evaluation; no automatic model promotion, no official or independent accuracy claim.
- New commands RUN_102..RUN_108, 46 new source tests and safety guards; full 578/578 source test suite PASS in development container.
- Details and fresh Windows commands: `docs/V180_RECOGNITION_IMPROVEMENT_AND_HEAD_FINETUNE.md`.

# ActionLens v0.17.0 — Training-only ML ablations and development evidence audit

- Read-only signed-by-hash inspection of frozen v0.15 fit/development results, small pooled improvement and calibration trade-offs; no promotion.
- Three fixed top-five reranker strategies tested through P02/P03/P04 leave-one-participant-out: original 9 features, participant-balanced 9 features, and rank/score only. P05/P06 remain development-only, P01 forbidden.
- Immutable result reports, HTML dashboard, deterministic replay, 25 additional regression tests (532 in total). No new GPU inference, dataset downloads or TSM backbone training.
- Windows launchers RUN_97–RUN_101. See docs/V170_RESEARCH_DIAGNOSTICS_AND_MODEL_STRATEGIES.md.

# ActionLens v0.16.0 — Official train cohort, opt-in media and GPU batch preparation

- New participant-disjoint five-video train/dev cohort planner using only **official EPIC_100_train video and participant metadata**, prioritizing existing local footage, with explicit cohort lock *before* inference. The repeatedly inspected `P01` participant is excluded. Optional train/validation ID overlap guard.
- New consent-gated official downloader for **one** potentially large training video at a time, and separately consent-gated one-video full EPIC TSM GPU inference reusing the strict checkpoint and resumable journal.
- New audits pin checkpoint SHA256, pinned official TSM Git revision, 8-frame RGB preprocessing, 4s/2s temporal windows and complete reports; reject tampering, partial inference, cross-split leakage or unwanted overwrites.
- Freeze five validated reports into the already-tested v0.15 train-only protocol; existing reranker training/dev/audit launchers remain unchanged. No real training or model improvement claimed until data is collected and runs complete.
- 51 additional tests over previous 456 (507 total expected). Source ZIP contains no original video, PyTorch packages or trained checkpoints. See `docs/V160_TRAIN_DATA_COHORT_AND_GPU_BATCH.md` and launchers `RUN_89`–`RUN_96`.

# ActionLens v0.15.0 — Train-Only Reranking and Reliability Evidence

- 62 new tests; frozen protocol rejects P01_11 validation data, participant overlap, truncated/changed prediction sources, insufficient train/dev groups, and tampering.
- New deterministic nine-feature learnable EPIC top-five reranker and distinct five-feature top-1 correctness calibrator. Neither is a pretrained TSM weight change. Only official `EPIC_100_train.csv` can provide fitting labels.
- Separate participant-grouped development reports include agreement, internal mAP, Brier, ECE and corrected/introduced errors. They are not official EPIC challenge scores or an independent final held-out evaluation.
- New single-video research error triage flags v0.14 regression; no model promotion based on inspected `P01_11`.
- `RUN_81` through `RUN_88` supply fresh-session validation, inventory, immediate research review, optional consent-gated training/dev, and deterministic audit.
- Preserve existing checkpoint/video/model/output/history through the same incremental installer.

# ActionLens v0.14.0 — major ML performance statistics and frozen recognition candidate

The v0.9.1 complete EPIC TSM inference and accepted highlights remain the protected baseline.
v0.14 adds detailed recognition-error attribution, class F1, top-5 reachability,
score reliability and selective risk, one frozen model-only top-5 sequence
candidate, plus a participant-grouped future benchmark workflow. NO claimed
improvement without independent unseen participants. See
`docs/V140_ADVANCED_ML_PERFORMANCE.md` and run `RUN_76` through `RUN_80`.

---

# ActionLens Release Notes

## v0.11.0 — EPIC TSM performance statistics

Added 31 regression tests and model-only statistics with class/object frequencies, score distribution, margins and CUDA processing throughput. Optional post-hoc evaluation reports midpoint-aligned verb/noun/action agreement, top-5 joint evidence, macro recall, temporal precision/recall/F1, internal single-video mAP, score-bin reliability and abstention tradeoffs, v0.9 stride vs v0.10 fixed consensus, and highlight coverage. No source media, saved model, v0.9.1 accepted MP4, or v0.10 labeled MP4 is replaced. Outputs: `reports/v110/`. Run 61 then 62, 63, 65, 64. This remains ONE INSPECTED VALIDATION VIDEO; do not claim official challenge accuracy, calibration, or model improvement without an independent multi-video evaluation.
# ActionLens v0.9.0

**Full EPIC TSM video inference + action-based highlight selection and post-hoc benchmark.**

Windows v0.8.4 strict checkpoint and EPIC eight-window CUDA inference are confirmed. This release introduces a complete-video pipeline and strict refusal of partial model evidence for published summaries. Model predictions remain independent of evaluation annotations.

Changes: resume-capable full EPIC inference launcher with preflight and 8-window artifact backup; duration-constrained pair-diversity selector; verified predicted class names and action provenance; guarded MP4 rendering with encoded-duration budget check; post-hoc three-way evaluation; technical acceptance report; expanded regression tests and handover notes.

**No claim of successful Windows full-video EPIC inference or improved metrics until user runs acceptance commands.**

See `docs/V090_EPIC_FULL_VIDEO_AND_SUMMARY.md` and `docs/CURRENT_HANDOVER.md`.


## v0.9.1 — Provenance & technical acceptance hardening

Adds read-only full EPIC model/output lineage verification and strict acceptance gate; rejects v0.6 imported-summary provenance, stale or tampered output JSON, broken checkpoint/detection source identity, and summaries that do not match deterministic model predictions. Keeps v0.9 selector, CUDA runner, and all older data unchanged. Full Windows media acceptance is pending user-run commands RUN_49–RUN_54. Development tests 237 PASS.

## v0.10.0 — Model-only action/object labels and interpretable review

Protects the fully verified Windows v0.9.1 full EPIC checkpoint-to-video lineage (281 windows, 168 action intervals, 84.051-second rendered MP4, 237/237 source tests). Adds full-video top-5 temporal evidence review, ambiguity bins, *non-official* provisional video-family hypothesis, all distinct top-1 EPIC noun predictions and their source/highlight coverage, offline HTML timeline, object-name CSV and JSON, original-to-concatenated highlight SRT, optional separately burned-in captioned MP4, and reproducibility/duration audits. **No bounding boxes or claims of object localization**; no GT used to generate labels. New scripts RUN_56–RUN_60; source tests expanded by 26 cases including real FFmpeg subtitle overlay. Windows native v0.10 acceptance is pending.


## ActionLens v0.12.0 — model-only temporal refinement experiments

A protected continuation of the v0.11.0 Windows-verified 294-test baseline.
This release creates two preregistered model-only top-5 temporal fusion
candidates, an honest post-hoc comparison at IoU 0.1–0.5, a reproducibility
audit and a blocked-by-default multi-video evaluation protocol. No TSM weights,
GPU dependencies, source media, original highlights or existing reports are
changed. Full instructions: `docs/V120_TEMPORAL_REFINEMENT_AND_VALIDATION.md`.
This is **not** a demonstrated accuracy gain or official EPIC test score.

## v0.13.0 — Frozen temporal error taxonomy and reproducibility

- Post-hoc per-event error taxonomy at temporal IoU 0.1, 0.3 and 0.5: one-to-one
  TP, false-alarm categories, missed-GT categories, start/end boundary error.
- Recompute and require exact equality with previous v0.12 full comparative
  metrics; validate every TP/FP/FN count with the shared class-aware evaluator.
- Standalone HTML reviewer and deterministic JSON audit; 4 Windows launchers.
- Never select a temporal winner or modify model inference, checkpoints,
  accepted highlight MP4, or previous reports based on inspected `P01_11`.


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

## v0.27.0
Adds frozen expanded-cohort evaluation (nine policies), paired coarse-grid recognition, descriptive dense recognition, temporal metrics and separate role aggregates, and a CPU-only reproducibility audit. No new downloads, training, or weight changes. Native real-cache evaluation pending.

## v0.28.1 — Acquisition throughput and installer hotfix

Installer now requires manifest 0.28.1. RUN_151 5 3 runs up to three distinct video transfers concurrently; use 1 or 2 as second argument for lower concurrency. Existing locks, plan schema (0.28.0), official MD5 checks, staged partials, and free-space guards remain unchanged. Progress lines may interleave. No guaranteed speed increase; remote bandwidth may be shared. RUN_153_EXPORT_BROWSER_LINKS_V281_FRESH_WINDOWS_CMD.cmd writes reports/v280/browser_download_links.html from the frozen plan (default five if not frozen). Save original MP4s with exact names in Downloads, then RUN_154_IMPORT_BROWSER_DOWNLOADS_V281_FRESH_WINDOWS_CMD.cmd (optional first argument folder). Browser originals remain untouched, imports require space for a copy, and the same final audit RUN_152 applies. Browser downloads themselves are outside the CMD disk guard; do not run browser and CMD acquisition for the same files at the same time. No segmented downloader implementation in this hotfix.

## v0.30.0 — Frozen second-batch CPU evaluation
Reuses the exact nine v0.27 policies on verified P10_01, P13_09, P14_09 (training) and P15_08, P16_01 (fresh development). No GPU, downloads, prompts, training or selection. Locks v290 plan, audit, cache and train coverage hashes; separates roles and uses shared coarse anchors for recognition. Internal macro AP, pooled tIoU .3 event counts, per-video boundary errors and train-only class sparsity diagnostics. Run RUN_159 source gate, RUN_160 freeze, RUN_161 evaluation, RUN_162 audit. Reports in reports/v300. Preserves prior receipts; no overwrite on mismatch. Real-data Windows evaluation pending. EPIC-100 TRAIN footage is not an independent test of pretrained TSM.

## v0.31.0
Greedy capped class-support acquisition, distinct unused participants, frozen lineage, browser import and shared lock.

## v0.33.0 — Bounded storage and decoding proxy pilot

Preserves all official media, checkpoints, reports and old releases. Requires completed v320 audit. Fixed training videos P22_103 (HEVC) and P24_07 (H.264), 48 evenly spaced complete anchors each, 4/2/1s contexts. Baseline replay must match v320 probabilities within 1e-4 with no top1 or top5-set changes. Silent H.264 proxies: 720p30 CRF22 capped rate 2M, 480p30 CRF24 capped rate 800k. Each encode checks space for original-size cap plus 10 GiB reserve; output cap approximate, metadata must match duration within 0.15 s, expected dimensions, fps and codec. Failed partials preserved; no originals replaced. A completed proxy must have matching SHA-256 and receipt; completed sample predictions can be reused. Interrupted sample inference restarts only that sample set. The pilot measures paired midpoint recognition for fixed original4s, short2s, long70, actual derivative size, encode time and combined decode/inference time. Sparse samples do NOT provide temporal mAP. No development scoring, independent test, promotion, or new weights. No automated cleanup; proxies add storage until originals can be archived separately.

Windows: RUN_173_VERIFY_V330_SOURCE_FRESH_WINDOWS_CMD.cmd, RUN_174_FREEZE_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd, RUN_175_RUN_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd. Output reports/v330/proxy_pilot_result.json.

## v0.37.0

Added optional MediaPipe hand landmarks + EfficientDet-Lite0 object boxes, persistent proximity episodes, gated temporal candidate and interaction summary ablation, verified baseline guard, replay audit and audio-aware reference preview. New dependencies are opt-in and isolated. Native detector setup/inference pending; no camera compensation, contact validation or model promotion.

## v0.38.0

Added a boundary-aware contiguous-clip selector, soft motion and interaction fusion, exact noun compatibility candidates, structural and annotation overlap evaluation, deterministic report replay and strict-duration audio preview. No automatic promotion.

## v0.39.0
- Custom-video pipeline using pinned TSM, optional verified MediaPipe environment, dense temporal events, four summary options and strict audio export.
- Quality-first and balanced summary candidates; training-only benchmark and replay audit.
- Local clickable video timeline and report integrity audit. Native inference and annotation-based scoring pending.


## v0.40.0 — Semantic intelligence and video studio

Additive local candidate: bounded translation compensation, one-to-one gap-aware object association, confidence-constrained temporal and boundary refinement, multi-objective selection with 5–30% configurable budget, strict audio rendering, audited cache reuse, Tkinter studio, multi-video comparison, blinded review packs and rating ingestion, training-only paired experiment and holdout preparation. Reference retained. No weight updates, automatic promotion, independent scoring or GitHub publication. See `docs/V400_INTELLIGENCE_STUDIO.md`.


## v0.42.0 — Recognition research and unified Studio

Additive development candidate: opt-in local Faster R-CNN kitchen detector training, geometry-based contact classifier, constrained cached action reranking, adaptive summary guards, one-command fresh/reuse processing, interval normalization, guarded training/validation and human-overlap diagnostics. Reference retained; no automatic promotion, domain checkpoint, official benchmark score or new model download. See `docs/V420_RECOGNITION_RESEARCH.md`.

## v0.42.0 HF1 — performance and installation recovery

- Cumulative installer includes missing v420 launch script and all prior managed source.
- Exact audited base and within-job rendering reuse; copied byte hashes and media properties verified; original codec, intervals and recognition unchanged.
- Per-stage timing and `--force-render` comparison option. Explicit compatibility with historical v420 implementation fingerprint, with full replay and media validation.
- 28 new-version tests and 180 focused tests passed. Synthetic four-variant render 5.952088 to 3.062984 seconds with identical receipts. Actual native timing pending; no accuracy or end-to-end speed claim.


## v0.43.0 — Performance and verb-aware semantic Studio

Plan-only review, cross-version verified MP4 reuse, per-variant resumable rendering, verb-aware task policy, five-video cached training benchmark, opt-in single-pass and FP32 batch diagnostics. Existing functional source retained. Portable focused regression passed (200 tests: 180 previous and 20 new); Windows acceptance, full cohort and scientific validation pending. See `docs/V430_PERFORMANCE_AND_SEMANTICS.md`.


## v0.44.0 — Direct perception and hybrid semantic research

Direct fresh planning without intermediate renders, persistent exact crop/perception cache, six policies including experimental hybrid_task, separate bounded boundary candidate, shared-decode equivalence and optional encoder quality studies, plan-only evaluation and blinded preview ratings. Local OWLv2 frame-pack adapter and external contact evidence contract remain experimental. Sequential FP32, original encoder and reference remain defaults. See `docs/V440_HIGH_PERFORMANCE_PERCEPTION.md` for commands and limitations. Portable 21 new and 200 previous focused tests passed; native verification pending.

## v0.45.0

- Experimental Viterbi sequence inference and temporal-only/object-assisted ablation.
- Verified benchmark per-video checkpoints, no unnecessary re-decoding on resume.
- Separate proxy and retrospective annotated Pareto frontiers.
- Experimental phase-aligned shared decoding; legacy decoder remains default.
- Pinned OWLv2 model asset provisioning and source-bound frame inference workflow; weights not bundled or downloaded in build.
- NVENC preflight and skipped study receipt on incompatible driver; unchanged software production renderer.
- User-scope optional environment backup/restore; no driver or Toolkit changes performed by installer.
- Paired blind preview rating aggregation. Independent evaluation and pretrained contact-model execution remain pending.

## v0.47.0
Fixed cached ablations, hand-proximity and persistence proxies, expanded metrics, small optional pre-cap OWLv2 pilot. No automatic promotion.

## v0.48.0 — Learned Recognition Research
Adds NumPy-only learned residual ranking, train-only verb–noun compatibility, fixed candidate oracle, nested LOPO selection, top-label correctness calibration and fixed-class macro/weighted metrics. Existing functional source unchanged. Native scoring pending. No independent test or model promotion.

## v0.49.0 — Advanced Recognition Research
Adds six fixed experimental methods with three matched controls, participant-disjoint multi-objective model selection, confidence calibration, selective prediction, Pareto diagnostics and persistent numeric feature caching. Preserves all earlier functional modules and protected local data. Native evaluation pending.


## v0.50B — Guarded multimodal interaction research

Cache-only hard-negative residual ranking over the matched v490 factorized control, with hand/object geometry, fixed confidence gates, nested validation and bounded future acquisition queues. Run `RUN_235_VERIFY_V500B_QUICK_WINDOWS_CMD.cmd` then `RUN_236_INTERACTION_RESEARCH_V500B_WINDOWS.ps1`. See `docs/V500B_INTERACTION_RECOGNITION.md`. Portable focused tests passed; native accuracy and independent evaluation pending. Contact is not validated.

## 0.50.0-c

Add deterministic, event-aware semantic and continuity planners for the frozen factorized and equal-scale predictions. Compare 30 exact 15% plans with 10 preserved historical plans; score common predicted-event metrics and native annotation overlap. Include neutral local preview and rating collection. Portable focused suite: 83 tests across v470–v500c, including 14 new tests. Native scoring and human review pending. No changes to prior functional modules.

## v0.50D HF1 — EPIC identifier compatibility

Fix the stage-D inventory, participant exclusion, media lookup and selected-video scoring paths for EPIC identifiers with two, three or four ASCII-digit video suffixes (including P02_1000). Historical fingerprinted modules remain unchanged. The selected-video reader retains the existing Action representation and rejects mismatched participants, invalid time intervals and out-of-vocabulary class IDs. The expanded staged fixture covers a four-digit training ID and a four-digit validation ID through freeze, prediction and score. Portable tests: 18/18 stage D, 101/101 combined v470–v500d. Native metadata and held-out performance remain unverified. Run RUN_239_VERIFY_V500D_QUICK_WINDOWS_CMD.cmd and RUN_240_HELDOUT_PREFLIGHT_V500D_WINDOWS.ps1 only; no new inference is authorized.

## v0.50D HF2 — variable-width EPIC identifiers

Remove the fixed video suffix-width restriction in the stage-D validator: two ASCII digits for the participant, an underscore, and one or more ASCII digits for the video suffix. Exact metadata IDs and leading zeros are preserved; no filename aliasing or normalization. Apply the same grammar to metadata, selected-video scoring, local media lookup and historical filename exposure scanning. Metadata parsing now reports the filename and CSV line on a malformed row; invalid metadata and participant mismatches still fail closed. Historical fingerprinted modules remain unchanged. Portable focused tests: 22/22; combined recent v470–v500d: 105/105. Synthetic staged inventory, freeze, prediction and score cover a single-digit held-out ID and mixed-width training metadata. Native metadata inventory and held-out performance remain unverified. Run RUN_239_VERIFY_V500D_QUICK_WINDOWS_CMD.cmd and RUN_240_HELDOUT_PREFLIGHT_V500D_WINDOWS.ps1 only; no new inference is authorized.
