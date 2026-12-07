# ActionLens — Action-aware first-person video summarization (v0.49.0)

Research software for egocentric verb–noun recognition, object/hand perception, temporal action localization and approximately 15% duration video summaries. The production reference is unchanged; learned methods are experimental.

## Latest verified development results

Five previously inspected EPIC-KITCHENS-100 training participants; 2,751 eligible anchors. Nested participant-disjoint evaluation excludes each outer participant from reranker training, inner selection and calibration. It does **not** establish untouched independent generalization; original TSM training exposure is unchanged.

| Method | Accuracy | Macro F1 | Internal temporal mAP |
|---|---:|---:|---:|
| Reference | 55.62% | 38.78% | 0.338434 |
| Equal-scale | 57.47% | 43.71% | 0.400007 |
| Learned compatibility | 58.27% | 40.89% | 0.384511 |
| Factorized (selected in all outer folds) | 59.69% | 41.35% | 0.393650 |
| Sequence | 59.80% | 40.38% | 0.375482 |

Complete v0.49 native research run: 89.45 s on the owner's Windows machine; zero new backbone inference or media decoding. Native focused gate: 13/13 tests. Full cumulative regression not rerun. Top-50 action oracle 2,666/2,751 (96.91%), a ground-truth diagnostic rather than achieved accuracy. Human summary quality and independent evaluation remain unvalidated.

## Reproduce

- [Reproduction guide and required inputs](REPRODUCIBILITY.md)
- [v0.49 method details](docs/V490_ADVANCED_RECOGNITION.md)
- [v0.48 nested evaluation](docs/V480_LEARNED_RECOGNITION.md)
- [All available curated native research findings](research/findings/README.md)
- [Historical release notes](RELEASE_NOTES.md) and [historical README](docs/HISTORICAL_README.md)

`python research/verify_publication.py` verifies publication integrity and aggregate metrics without any media, GPU or additional dependencies. Native Windows cached reproduction uses `RUN_231_VERIFY_V490_QUICK_WINDOWS_CMD.cmd` and `RUN_232_ADVANCED_RESEARCH_V490_WINDOWS.ps1` once the original external inputs and environment are present. See the guide for limitations and exact checksums.

No dataset videos, original annotations, pretrained weights, virtual environments, user logs or private local predictions are redistributed. Obtain external assets under their original terms. No new software license is asserted; review existing rights before redistribution or licensing.
