# ActionLens

**v0.50.0 — Research publication snapshot**

ActionLens investigates egocentric action recognition and semantic video summarization with a configurable duration budget (15% in the reported experiments). It combines pretrained verb/noun recognition, cache-first factorized reranking, confidence analysis, hand/object proximity evidence and event-aware summary selection.

## Latest findings

| Evaluation | Reference action accuracy | Factorized action accuracy | Eligible anchors |
|---|---:|---:|---:|
| Five-participant development CV | 55.62% | 59.69% | 2,751 |
| Two-participant project-held-out evaluation | 20.17% | 22.19% | 347 |

Factorized reranking improved both held-out participants, but the absolute generalization gap is substantial. Temporal neural and legacy interaction experiments did not beat the factorized recognition control. On the held-out cohort, continuity and consensus summaries each covered at least half of 21 of 103 annotated events versus 15 for uniform sampling. These are annotation proxies, not human preference or official challenge scores. No automatic production promotion.

- [Consolidated research report](research/RESULTS_V050.md)
- [Historical and current findings](research/findings/README.md)
- [Recognition metrics CSV](research/findings/v0.50_recognition_metrics.csv) and [summary metrics CSV](research/findings/v0.50_summary_metrics.csv)
- [Reproducibility guide](REPRODUCIBILITY.md) and [release history](RELEASE_NOTES.md)
- [Held-out protocol](research/findings/v0.50D/frozen_protocol.json) and [source/evidence provenance](research/reproduction/)

## Repository layout

`src/actionlens/` contains algorithms and the retained interface; `scripts/` and root Windows launchers provide experiments; `tests/` contains regressions; `docs/` contains historical stage guides; `research/` contains curated results and input fingerprints. The v0.46 Studio launcher remains `RUN_225_OPEN_V460_STUDIO_FRESH_WINDOWS_CMD.cmd`. The earlier five desktop interfaces and 27 launchers are retired from this snapshot; historical algorithms remain for reproducibility. Historical direct GUI commands may require restoration.

## Start here

Run `python research/verify_publication.py` from the repository root for a standard-library-only publication audit. It does not download data or run inference. A fresh clone does not include local data, weights, environments or cached probabilities. Read [REPRODUCIBILITY.md](REPRODUCIBILITY.md) before executing research or GUI commands. On an existing compatible native Windows installation use the focused RUN_227–240 gates as documented; do not rerun expensive completed experiments.

## Data and external models

EPIC-KITCHENS videos and annotations, pretrained checkpoints and third-party assets must be obtained from their official sources under their applicable terms. This repository does not redistribute these assets or the private original evidence archives. See [publication scope](PUBLICATION_NOTES.md).

## Open research questions

Noun recognition under domain shift, calibrated abstention, active-object perception, verified hand–object contact, a larger untouched evaluation cohort and blinded human evaluation remain unresolved. P18/P32 are now inspected diagnostic participants and must not be treated as untouched after tuning.
