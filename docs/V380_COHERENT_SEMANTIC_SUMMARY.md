# v0.38.0: coherent summary selection

This cumulative research release preserves the v0.37 model environment, predictions, detections and all previous source modules. It consumes the frozen v0.36 and v0.37 local reports, requires their exact hashes, and checks the source cohort through the v0.37 baseline guard. It does not download videos or weights, train models or access development labels. The official EPIC noun class dictionary is read locally; the first run freezes its hash. No policy promotion occurs.

## Selection

Four candidates are compared against five existing policies. `coherent_motion` uses the original reference timeline and motion. `coherent_fused` adds soft persistent-proximity evidence, with a large-box attenuation factor. `coherent_semantic` additionally requires an exact normalized noun or conservative alias match. `coherent_temporal` uses the already generated v0.36 temporal recognition candidate with semantic support. None changes the default recognition model. Frame support is aggregated, not object-specific contact confidence; terminal episode boxes are a coarse size cue. Unmatched nouns are not penalized, merely not boosted.

Candidate spans use action boundaries or subdivisions of long events, between 2.5 and 10 seconds; a final budget-fill span may be shorter (at least 1 second). The greedy score combines duration-weighted recognition confidence (0.40), diminishing-return pair diversity (0.25), motion (0.12), interaction evidence (0.10), predicted rarity (0.08), temporal coverage (0.05), minus a per-second cut penalty (0.12/duration). It is a heuristic, not an exact global optimum. Contiguous spans are merged after selection, so final continuous clips can exceed ten seconds. All intervals are validated and constrained to 15% of source duration. Ground truth enters only after selection.

The structural comparison counts actual continuous runs and distinct predicted action pairs with at least 0.5 seconds of selected time. These are proxies, not human-rated coherence or true recognition accuracy. A lower selected mean model score is a trade-off, not calibrated uncertainty. Real cached-timeline replay is documented in `V380_OFFLINE_REPLAY_AGGREGATE.json`; offline replay did not have the noun dictionary or annotation CSV, so semantic candidates and annotation scoring remain native tasks. Camera-motion compensation, robust tracking, and arbitrary custom-video integration are deferred.

## Windows workflow

1. Install this cumulative source using the supplied installer; use the existing installed ActionLens research directory.
2. RUN_193_VERIFY_V380_SOURCE_FRESH_WINDOWS_CMD.cmd
3. RUN_194_RUN_V380_SUMMARY_FRESH_WINDOWS_CMD.cmd
4. RUN_195_AUDIT_V380_SUMMARY_FRESH_WINDOWS_CMD.cmd
5. Open reports/v380/experiment/review.html. Run `RUN_196_RENDER_V380_PREVIEW_FRESH_WINDOWS_CMD.cmd P21_01 reference_diverse_motion` and `RUN_196_RENDER_V380_PREVIEW_FRESH_WINDOWS_CMD.cmd P21_01 coherent_fused` for a comparison. Use `coherent_motion`, `coherent_semantic`, or `coherent_temporal` to render additional candidates. Existing outputs are not overwritten.

Rendering retains an available source audio stream and probes the container duration. If it exceeds 15%, a bounded tail trimming/re-encoding retry is performed. The receipt records whether trimming occurred; actual visual/audio quality and synchronization still require viewing. This is a local preview, not a human-evaluated summary. The generated human-review CSV is a blank template, not a completed study. Keep reviewer records outside the immutable experiment folder. Never publish raw research media, per-video evidence or personal reviewer identifiers without authorization.

`V370_DETECTOR_ENVIRONMENT_OBSERVED.txt` records the packages from the successful native v0.37 experiment; it is not a newly tested install lock. Reuse the existing environment.
