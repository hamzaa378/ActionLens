# v0.49 — Advanced cache-only recognition

Run RUN_231_VERIFY_V490_QUICK_WINDOWS_CMD.cmd then RUN_232_ADVANCED_RESEARCH_V490_WINDOWS.ps1. Uses the existing main Python and NumPy; no package installation, raw video decoding, neural backbone inference or rendering. Same five frozen historical v480 probability caches and train annotations; baseline parity 1530/2751 required. Do not regenerate media caches on missing file errors.

## Fixed research methods
- Reference long70, equal-scale and learned compatibility retained as matched v480 controls.
- Nonlinear conditional ranker: 33 fixed features (raw, tanh, bounded squares and interactions), residual conditional-softmax objective with regularization.
- Balanced nonlinear ranker: bounded inverse-square-root action-frequency weighting, with participant-balanced starting weights. Reweighting changes total participant balance.
- Neural: trainable 9-8-1 tanh residual MLP with fixed initialization and 24 full-batch steps; CPU only.
- Boosted: 24 regularized gradient boosting rounds selecting from 27 fixed binary decision stumps. Not XGBoost or unrestricted trees.
- Factorized: separate candidate-group marginal verb and noun likelihood objectives; combine residual logits with train-only pair compatibility. Not full-vocabulary independently trained classifiers. Training uses candidate-supported action anchors.
- Sequence: factorized emissions, top-12 masked candidates, Viterbi with smoothed verb/noun transitions from adjacent annotated training anchors. Fixed existing anchor boundaries; no sub-second boundary refinement. Raw confidence is local emission probability, not path posterior.

Inner leave-one-participant-out selection uses fixed utility 0.5 accuracy + 0.3 macro F1 + 0.2 internal mAP, averaged over validation participants. Outer participant excluded from training, validation, and calibration. Fifteen unique training subsets instead of 25 repeated fits; memo local to a run. Predictions frozen before outer scoring. Same classification and calibration metrics as v480 plus selective accuracy at 25/50/75/100% coverage and post-hoc Pareto/identical-prediction diagnostics. No pruning based on outer labels during training. Pareto analysis is exploratory, not a deployment gate. No new architecture performance claimed before native results.

Numerical features cached as compressed NPZ with pickle disabled and separate SHA-256 receipt, bound to the source probability digest, feature and research implementation hashes, NumPy version and duration. Original source cache and annotation hashes checked each invocation. Rebuild derived cache if fingerprint changes or bytes differ. Local trusted cache; not resistant to deliberate simultaneous alteration of data and receipt. Use one research process at a time. Existing v480 modules untouched. Reports in reports/v490/nested_* and evidence ZIP in Downloads.

Previously inspected five training participants only; not independent generalization. Original TSM training exposure unchanged. Internal temporal mAP is not official challenge mAP. Confidence AUROC/AP measure correctness. Full historical regression not repeated. Reference production settings unchanged. Independent evaluation, adaptive attention, finer boundary refinement and new backbone experiments remain future work.
