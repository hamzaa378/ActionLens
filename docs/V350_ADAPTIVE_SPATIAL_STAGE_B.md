# ActionLens v0.35.0 — integrated Stage A and Stage B

## Scope and progression

ActionLens targets first-person MP4 video (approximately 2–10 minutes), action/object-interaction recognition, temporal localization and duration-constrained action-aware highlights (~15% of input duration) exported as JSON and MP4. Existing pipelines remain unchanged. Stage B strengthens recognition and provides a searchable clip-window review; it does not implement hand/object tracking, produce localized event boundaries from sparse anchors, or replace the current summary policy.

## Verified prior findings (owner Windows log)

The v0.34 spatial pilot used 5 training participants, 320 sampled anchors, 233 eligible midpoint matches, 71 unannotated and 16 ambiguous anchors. The reference `center_long70` achieved 133/233 (57.08%) top-1 pair agreement. `panorama_4s` improved its matched `center_4s` baseline from 125 to 131 correct, but did not exceed the reference. Stage A conservative leave-one-participant-out selection with minimum gain of two matches the reference; gain of one yields 128/233. These are not independent benchmark results. The Stage A audit source and nine tests are retained under `research/v350_stage_a/`. The public fixture is synthetic; actual per-video reports remain local.

## What Stage B adds

- Reuses the complete v340 audit, including the historical center replay, original input/checkpoint fingerprints and frozen plan; locks the same acquisition guard. Rejects missing, changed or incomplete evidence and non-training participants.
- Reconstructs center long70, unconditional multiscale long70 and unconditional noun-spatial long70 as controls and checks their recognition metrics against v340. Six fixed exploratory adaptive rules use normalized entropy or top-two probability margins to request additional views. When triggered, a candidate must have support from at least two of the three additional views. Noun-only rules also require the winning verb to remain unchanged. No annotation is supplied to the routing function.
- Reports paired corrected/introduced errors, verb/noun/action top-1 and pair top-5, duration strata, confidence and disagreement bins, top-1 correctness Brier/ECE/binary log loss, class recall and baseline confusion atlas. Participant-disjoint exploratory selection requires at least two additional correct anchors on the other participants. Tie-breaks prefer reference, then fewer estimated forwards, then policy name.
- Computes simulated forward counts: three center forwards plus nine for any triggered anchor; unconditional four-view requires twelve per anchor. No timing or real adaptive GPU inference claim. Current experiment reads already-computed views. The future execution path can compute the center gate first and request spatial crops only when needed.
- Reproducible immutable Stage B report directory with SHA-256 inventory, aggregate HTML dashboard, searchable prediction-only sparse review and local per-anchor JSON. The exported `publication_aggregate.json` excludes participant/video IDs, raw annotations, asset hashes, local paths and individual predictions; includes aggregate plan fingerprint and limitations. Keep raw local reports out of a public repo.

## Windows

Install via the manifest-verifying installer; it preserves datasets, third-party source, weights, caches, reports and local configs, backing up changed source. Run in order:

1. `RUN_180_VERIFY_V350_SOURCE_FRESH_WINDOWS_CMD.cmd` (all legacy + Stage A + Stage B source tests)
2. `RUN_181_RUN_ADAPTIVE_SPATIAL_V350_FRESH_WINDOWS_CMD.cmd` (CPU-only replay/audit + scoring; reads original assets for verification, no GPU or downloads)
3. `RUN_182_AUDIT_ADAPTIVE_SPATIAL_V350_FRESH_WINDOWS_CMD.cmd` (recompute all reports and byte-compare, refuse overwrite)
4. `RUN_183_OPEN_V350_REVIEW_FRESH_WINDOWS_CMD.cmd` (open two local HTML reports, optional)

Outputs `reports/v350/stageB/`, frozen plan `reports/v350/stageB_plan.json`. Rerunning identical inputs verifies existing reports, not overwrites them. If there is a mismatch, preserve the evidence and investigate; do not delete files merely to make the audit pass. Stage A outputs in existing timestamp directories are not modified. Windows Stage B result evidence was subsequently provided and its included report hashes were verified; see the public findings. A separate native console/audit log was not provided.

## GitHub release boundary

After Windows Stage B run and audit pass, publish a clean source-only snapshot with the reviewed aggregate report and a short results note. Do not commit `.venv`, datasets, weights, downloaded third-party repos, outputs, reports, state, backups, raw annotations, local anchor review, or media. The built-in .gitignore protects these root directories; manually check `git status` and review the staged file list. The public Stage A fixture is synthetic. The source contains dataset identifiers and historical experiment constants required by research guards; raw per-video Stage A/B reports are not distributed. Do not claim independent test accuracy, official EPIC action mAP, FPVSum F1, or achieved highlight coverage without actual independent evidence. Verify dataset and checkpoint license conditions separately before redistribution; no such assets are packaged here.

Next gate: participant-disjoint validation on new training participants (not protected development labels), then dense inference and event consolidation of a fixed candidate; benchmark action localization and compare 15% duration-budget highlight summaries. Protected independent evaluation remains separate. Default remains center_long70.
