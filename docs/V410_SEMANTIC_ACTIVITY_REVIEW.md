## v0.41.0 HF1 — Windows file URI compatibility

Normalizes review media paths to absolute paths before URI conversion; uses a portable temporary-directory fixture and adds relative/rooted path URI regression coverage. Native Windows re-verification pending. Release schema and version remain 0.41.0; no research algorithm or model change.

# v0.41.0 — Semantic activity review and task-aware summarization

Additive experimental release. All v0.40 functional modules are preserved. The historical reference remains the default recommendation. No new neural detector is trained or downloaded by this release.

## Workflows
- `RUN_204_VERIFY_V410_SOURCE_FRESH_WINDOWS_CMD.cmd`: new tests, then historical v400 source gate.
- `RUN_205_CALIBRATE_V410_FRESH_WINDOWS_CMD.cmd`: participant-held-out monotone calibration diagnostic using audited v400 training report bins. The calibration mappings are NOT deployed. Repeat to verify exact replay. ECE is a sample-weighted mean of per-video ECE, not pooled ECE.
- `RUN_206_BENCHMARK_V410_FRESH_WINDOWS_CMD.cmd`: native frozen training cohort comparison; original media and previous caches required; no GPU inference. Repeat to audit exact manifest replay. Annotations are only used after selection. All summary structural metrics use the fixed reference timeline.
- `RUN_207_OPEN_V410_STUDIO_FRESH_WINDOWS_CMD.cmd`: reuse an existing v400 job. For fresh inference, first use the v400 Studio (RUN_203). Choose reference, event_coverage and/or task_aware; configurable 5–30% budget.
- CLI `python scripts/semantic_activity_v410.py --mode reuse --video PATH --base-job V400_JOB --job NEW_JOB --ratio 0.15 --policies reference event_coverage task_aware`.
- CLI audit: `--mode audit --video PATH --job NEW_JOB`.
- Edit from review.html, export JSON, then CLI `--mode edit --video PATH --job NEW_JOB --edit EDIT_JSON --output UNIQUE_EDIT_NAME`. Validates fingerprint, chronological intervals, source bounds, no overlap and budget; writes new files to outputs/v410_edits. Existing jobs remain unchanged.
- Human interval scoring: `--mode human-overlap --human-spec PATH` using `configs/v410_human_intervals.example.json` as schema example. The example is synthetic; the score is generic interval-overlap F1, not the official FPVSum protocol. Provide actual manually annotated intervals, not fabricated ratings.

## Algorithm and limitations
Task grouping uses exact manually defined kitchen noun aliases and contiguous predicted noun groups; unknown nouns are `other`. It does not establish actual tasks. Candidate scoring combines confidence, action novelty, task novelty, chapter coverage, completeness, motion, proximity and cut penalty. All weights are fixed exploratory choices. The comparison on a common reference timeline avoids inconsistent predicted-event denominators. The activity report exports chronological CSV and JSON, plus browser clip editor, sampled boxes and landmarks; overlay is approximate and requires local browser playback. v410 GUI/browser interactions need Windows verification. No physical contact, identity tracking accuracy or calibrated multiclass claim.

Native HF1 benchmark and cache-reuse rendering passed. Interactive overlay/edit validation, a new domain-specific detector, a new egocentric interaction checkpoint, official independent EPIC/FPVSum evaluation and human ratings remain pending. Retain v400's holdout planning and blind review tools. No independent-test or promotion claims.
