# V0.50C: frozen-recognition semantic summary research

This is an additive research release. Default production recognition and rendering are unchanged. The v0.50B native predictions and v0.45 historical plans are replayed, not regenerated. The five videos are previously inspected training participants. No independent validation or human summary preference is claimed.

## Inputs

- `reports/v500b/nested_20261207_214841_993/frozen.json`: exact native evidence SHA-256 `359965574e382cd6837ba790459afb669905255ba86364020c5d0b46c4f72a9d`. If this file was moved, pass `-FrozenPath` to the PowerShell runner. Extract the original `frozen.json` from the verified V050B evidence archive, not a new rerun.
- `reports/v450/experiment/local_summary_plans.json`: SHA-256 `a4835caa59d596453802781a24680b8d2a57042dbbfc9d45cdf0dd019e5c4d7d`.
- `datasets/epic_kitchens/annotations_source/EPIC_100_train.csv`: SHA-256 `2d692435e217a3fb199e094d034ac051ddcd685f97e7b83f444c12183d53f162`.

These assets are not included. The durations and identities are pinned to the actual historical evidence. Recognition windows are reconstructed using the same stride-1 grid as v480. Midpoints define disjoint Voronoi intervals. Planning takes only frozen predictions and historical intervals. Ground truth is parsed after plans are frozen and hashed. Annotation file fingerprints are checked before and after scoring.

## Policies

- uniform: equal-length centered clip in each quarter.
- confidence: confidence-only greedy selection of candidate windows.
- semantic_factorized: calibrated factorized scores with diminishing returns for verb–noun, verb and noun coverage, quarter coverage, event completeness and cut penalties.
- continuity_factorized: greater completeness and adjacency reward, stronger short-clip penalty.
- semantic_equal_scale: semantic planning on the equal-scale timeline.
- semantic_consensus: additional agreement reward between factorized and equal-scale recognition.
- historical_reference and historical_hybrid_task: original v450 intervals, not regenerated or padded; their budgets are close to, but not exactly, 15%.

New semantic candidate windows are 2.5–10 s, snapped when feasible to predicted event boundaries. Adjacent selected windows are merged; total continuous runs can exceed 10 s. The remainder is filled exactly, preferring extensions. Uniform clips are longer and may split events. Exact budget is a mathematical interval guarantee, not frame-accurate export duration. Object episodes group consecutive events sharing a predicted noun; these are not verified task labels. The optimizer is deterministic greedy, not globally optimal. Fixed weights are design choices, not learned human importance.

`V500C_PORTABLE_RESULTS.json` reports actual replay using the two uploaded verified evidence files, without annotation access. All 30 new plans meet the exact 15% budget; 10 historical plans are also compared. Common predicted metrics use the factorized timeline; distinct pairs require >=0.5 s cumulative coverage. Annotation coverage is duration overlap, not true summary F1; overlapping annotations counted per instance. Confidence is the duration-weighted calibrated correctness score, not proof of summary quality.

## Windows

Run `RUN_237_VERIFY_V500C_QUICK_WINDOWS_CMD.cmd` and then `RUN_238_SUMMARY_RESEARCH_V500C_WINDOWS.ps1` in the permanent installation. Output: `reports/v500c/summary_<stamp>/frozen_plans.json`, `score.json`, `SHA256SUMS.txt`, and a checksummed ZIP in Downloads. No inference, model training, video decoding, encoding, downloads, or environment changes.

Optional local preview: the runner creates `review_P30_101/review.html` after scoring. Give reviewers only the HTML, not `private_mapping.json`. They select the correct local source video and rate five neutral variants on relevance, completeness, coherence, low redundancy and audio continuity. Browser duration check is not a content hash; seeking is approximate. Export ratings JSON. Generate another participant/reviewer pack with `python scripts/research_v500c.py review --plan <frozen_plans.json> --video P21_01 --output <new_folder> --reviewer reviewer02 --seed 501`. Collect with `python scripts/research_v500c.py collect --folder <review_folder> --ratings <ratings.json> --output <new_report.json>`. No synthetic ratings are presented as human evidence.

Pretrained contact recognition, targeted OWLv2 acquisition, NMS prior to detector truncation, learned human importance, sub-anchor boundary localization, independent generalization and actual encoded summary quality remain outstanding. No extra OWLv2 work is launched in this stage. Preserve the v0.50B acquisition queue for a later separate pilot. Do not rerun v500a or v500b to obtain the frozen file if the original evidence ZIP is available.
