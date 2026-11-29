# v0.21.0 — Adaptive temporal context

This is an exploratory follow-up to the completed v0.20 train-split experiments. It does not establish independent generalization. The three inspected participants remain P02, P03 and P04; no P01/P05/P06 fitting or evaluation occurs. No production assets are replaced. The original 2-second stride and scoring anchors are fixed. The six-participant expansion remains a proposal; no downloads or new cohort locks are performed.

## Windows workflow
1. Install the cumulative release in the existing project folder.
2. Run RUN_121_VERIFY_V210_SOURCE_FRESH_WINDOWS_CMD.cmd. Requires NumPy in the existing Python environment (normally installed with the existing ML stack); no dependency installation occurs automatically.
3. RUN_122_FREEZE_ADAPTIVE_CONTEXT_V210_FRESH_WINDOWS_CMD.cmd audits the v0.20 inputs and freezes the new rules. No GPU needed.
4. RUN_123_OPT_IN_ADAPTIVE_CONTEXT_V210_FRESH_WINDOWS_CMD.cmd P02; enter ADAPT. Repeat individually for P03 and P04. Runs three forward passes per original anchor; no gradients or training. No overwrite; an interrupted run without a completed report must be restarted.
5. RUN_124_AUDIT_ADAPTIVE_CONTEXT_V210_FRESH_WINDOWS_CMD.cmd recomputes metrics from the complete probability cache without CUDA. Reports under reports/v210. The final aggregate appears only after all three participants finish.

## Fixed strategies
Weights are listed in 4s, 2s, 1s order. Long weighted: .6,.3,.1. Two scale: .5,.5,0. Asymmetric: separately mix verb marginals (.65,.25,.10) and noun marginals (.30,.50,.20), then multiply; this differs from mixing joint distributions. Adaptive: if both immediately adjacent original verbs agree with the current verb, use .75,.25,0, otherwise equal thirds. First and last windows use equal thirds. Uses future context, intended for offline video summarization; not causal or true duration estimation.

All rules were proposed after inspecting v0.20, so results remain exploratory. Actual annotated action duration is used only for post-hoc scoring. The gate is a hypothesis about stability, not a measured duration predictor. Rules do not consume ground truth. The full 97+300 normalized marginals for each scale are stored, allowing CPU reconstruction. The four previous strategies must reproduce top1, top5 sets and scores within 1e-4; numerical tie differences may block rather than silently change results. JSON caches can be tens of MB; protected reports stay outside the managed release. Audit reconstructs candidate metrics, not a separate neural inference replay. Fresh independent data, runtime benchmarks and highlight-quality evaluation remain required. Native CUDA path not verified by source-only tests.
