# Reproducing ActionLens v0.49.0

## Scope and tiers

1. **Result audit:** `python research/verify_publication.py` verifies published file hashes and recomputes accuracy, macro precision/recall/F1 and weighted F1 from the released aggregate confusion tables. No extra dependency or media needed. This is not rerunning learning or annotation matching.
2. **Cached learning reproduction (original environment):** Python 3.12.10, NumPy 2.5.4 (owner environment), original five historical probability caches and the pinned annotation CSV/plans. The new rankers require NumPy, not new GPU inference. Use an existing ActionLens installation or place the source in a separate working tree and reconstruct the local inputs below. Do not overwrite another installation's data. `RUN_231_VERIFY_V490_QUICK_WINDOWS_CMD.cmd`, then `RUN_232_ADVANCED_RESEARCH_V490_WINDOWS.ps1`; for v0.48 use RUN_229 and RUN_230. Fresh-clone execution is conditional on external inputs.
3. **Backbone/cache regeneration:** the historical acquisition and cache scripts are supplied (`RUN_01` onward; read docs/V320* and docs/V340* plus docs/V450*). Obtain EPIC-KITCHENS-100 from its official site (https://epic-kitchens.github.io/), original TSM source/checkpoint and MediaPipe/OWLv2 assets through the pinned acquisition scripts and their terms. This package has not independently regenerated the external historical cache bytes. Exact replay may require the owner's original caches/receipts; a newly regenerated cache that fails a frozen checksum is not the same experiment. Do not bypass gates.

## Exact cached inputs

Paths relative to project root:

- `reports/v450/experiment/plan.json`: copy the included `research/reproduction/v450_benchmark_plan.json` to this location if absent and verify the canonical digest using the code.
- `reports/v340/spatial_plan.json` and `reports/v320/third_cache_plan.json`: original frozen local plans; not present in the available publication evidence.
- `reports/v320/cache_P21_01.json`, `cache_P22_103.json`, `cache_P24_07.json`, `cache_P28_111.json`, `cache_P30_101.json`: original historical probability caches; not included. The guarded P30 cache from v0.46 is **not** interchangeable.
- Official training annotation file: `datasets/epic_kitchens/annotations_source/EPIC_100_train.csv` (`ANNOTATION_REL` from the shared protocol). Original bytes are not included. See `research/reproduction/input_fingerprints.json` for recorded SHA-256 and canonical benchmark plan digest.

The native runner enforces 1,530/2,751 reference correct and per-participant baseline parity, cache/plan/annotation identity, one outer fold per participant, four inner validation folds per outer fold, and freezes predictions before outer scoring. Feature caches are generated automatically and can be reused. Exact wall times are hardware dependent.

## Methods and metrics

Reference long70; equal-scale; train-only compatibility; conditional ranker; expanded nonlinear rankers; class-balanced ranker; 9-8-1 residual MLP; boosted stumps; factorized candidate-group verb/noun learning; Viterbi sequence decoding. See docs/V480_LEARNED_RECOGNITION.md and docs/V490_ADVANCED_RECOGNITION.md for fixed hyperparameters and evaluation. Model selection utility = 0.5 accuracy + 0.3 fixed GT-supported macro F1 + 0.2 internal mAP. Correctness AUROC/AP are binary correct/incorrect diagnostics, not multiclass AUROC/AUPRC. Temporal mAP is internal, not the official challenge metric. Oracle top-k is not achieved performance. Summary event coverage and diversity are proxies, not human judgments.

## Publication limitations

No original data/weights or frozen per-anchor predictions are included. Public aggregate scores can be independently checked, but exact model fitting and annotation alignment require external original inputs. The supplied code is cumulative, and no native full historical regression has been claimed for v0.49. Five previously inspected participants are not an independent test. Non-improving variants are retained. No automatic model promotion. Historical source archives and full native evidence ZIPs remain local; their fingerprints and selected public aggregates are indexed in `research/findings/PROVENANCE.json`.
