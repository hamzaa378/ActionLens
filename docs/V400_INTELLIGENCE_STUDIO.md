# ActionLens v0.40.0 — semantic intelligence and video studio

## Baseline and isolation

Built from exact v0.39.0 private cumulative source (SHA256 `73ccb1aba4647f4aead73fa8673247b798874cd312e847f6a7da7fb0042e2cc7`). Existing functional files unchanged. Local outputs under `outputs/v400`, experiments under `reports/v400`. Existing model/runtime, annotation, reports, and v390 jobs are read-only inputs. No downloads or GitHub action. New code uses existing NumPy, FFmpeg, FFprobe and standard library Tkinter. Native GUI requires Python's Tk support.

## Windows verification

Run `RUN_200_VERIFY_V400_SOURCE_FRESH_WINDOWS_CMD.cmd`, then `RUN_201_RUN_V400_BENCHMARK_FRESH_WINDOWS_CMD.cmd`, then `RUN_202_AUDIT_V400_BENCHMARK_FRESH_WINDOWS_CMD.cmd`. The last two recompute source-frame motion and use verified v360/v370 inputs; no GPU inference. A previously inspected five-video training cohort is used, not an independent test. The audit regenerates the full report and compares bytes. The historical reference summary is unchanged at 15%.

## Custom processing and regeneration

From the permanent project directory, use the existing `.venv\Scripts\python.exe`:

```
.venv\Scripts\python.exe scripts\intelligence_v400.py --mode reuse --video "C:\path\P30_101.MP4" --base-job P30_101_custom_20261130_152054 --job comparison01 --ratio 0.15 --policies reference balanced event_coverage continuity
.venv\Scripts\python.exe scripts\intelligence_v400.py --mode audit --video "C:\path\P30_101.MP4" --job comparison01
```

Choose a new job name for every regeneration. `reuse` audits the base v390 job and decodes original video for motion; no recognition/detector rerun. `fresh` first invokes unchanged v390 pipeline using new `--base-job` and `--job` names; supports `--device auto|cuda|cpu`, `--no-detector`. Native v390 fresh inference was verified on P30_101; integrated v400 fresh execution still requires Windows verification. `--ratio` is a fraction in [0.05, 0.30]. Nondefault-ratio `reference` is a newly computed heuristic, not an old result. `--policies` chooses MP4 outputs, while all four plans are always calculated. All MP4s enforce the selected duration cap and retain source audio when present. Run `RUN_203_OPEN_V400_STUDIO_FRESH_WINDOWS_CMD.cmd` to launch the Tkinter launcher. It supports video selection, base job selection, fresh/reuse, device, detector toggle, duration percentage, policy choice, progress log and browser comparison. Window closing while processing is blocked to avoid orphaned processes; no cancel button. Local HTML displays source and variants, clickable predicted event timestamps, search, structural metrics and per-selection score components. Original media remains external and must remain accessible. Browser codecs may limit local playback.

## Algorithms

Motion estimates integer translations within a ±5-pixel search in 64×36 grayscale samples, using a central crop, median brightness correction, bounded residual and texture/improvement/uniqueness checks. Ambiguous and border-limit displacements rejected. No affine/perspective correction, high-frequency motion or verified camera stabilization. This is analysis only, not a stabilization filter for the MP4. Tracking uses same-category one-to-one IoU associations with estimated translation and up to a one-sample missed detection, size attenuation, fingertip proximity and a persistence bonus. No verified hand identity, contact or robust re-identification. The conservative temporal candidate uses existing top-five-supported v360 corrections only, with confidence-ratio and semantic support tests; a small residual-based boundary shift (max ±0.25 s, minimum adjacent duration 0.25 s) is applied at sufficiently confident label transitions. All confidence values remain uncalibrated; Brier/ECE diagnostics of top-label correctness use annotation-matched anchors only. No threshold fitting or model updates.

Summary policies: unchanged historical reference at 15%; balanced; event_coverage; continuity. Greedy marginal scoring combines confidence, duration-diminishing novelty, predicted-event completeness, compensated lower residual, semantic proximity, temporal spread and cut penalty. Fixed exploratory weights; not a global optimizer, not learned importance. Candidate policy structural metrics use candidate timeline; reference uses original timeline. Predicted completeness is not ground truth. Train-only annotation coverage and internal temporal mAP are scored after selection. No automatic promotion.

## Human evaluation

```
.venv\Scripts\python.exe scripts\intelligence_v400.py --mode blind --job comparison01 --reviewer R01 --seed 42
```

Share only `reports/v400/blind/comparison01/R01/reviewer/` with the reviewer, plus original video separately. Do NOT share `PRIVATE_mapping.json`. It maps randomized neutral clip names to policies. Complete the CSV manually; 1–5 ratings for relevance/completeness/coherence/low redundancy, optionally audio continuity. Then:

```
.venv\Scripts\python.exe scripts\intelligence_v400.py --mode ratings --pack reports/v400/blind/comparison01/R01
```

Ratings must be complete; audio may be blank if not applicable. No fabricated human scores. A real study requires multiple independently recruited reviewers and a separate protocol.

## Holdout preparation

```
.venv\Scripts\python.exe scripts\intelligence_v400.py --mode holdout --holdout-files "C:\path\P99_01.MP4"
```

Illustrative filename only. Requires existing media; checks frozen v320 lineage, excludes P01 and previously used participants from recorded roles, rejects repeated participants, fingerprints files, probes duration, freezes candidate plan without reading annotations. This is candidate selection, not official split validation, model-training provenance verification or independent scoring. Do not claim independent test until those checks are completed. FPVSum and formal human evaluation remain pending.

## Verification scope

26 new portable tests (synthetic translation, tracking, boundary, budgets, reliability, actual audio encoding, mocked cache reuse and benchmark replay, blind ratings, holdout exclusion, manifest checks). 109 prior focused tests rerun. The actual uploaded P30_101 recognition and detection caches were independently replayed with neutral motion and no official noun vocabulary, since original footage and class maps were absent; this is a structural check only. Native full source gate, original-video motion benchmark, studio window and real user assessment pending. No GitHub publication performed.
