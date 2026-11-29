# v0.19.0 — Diagnose failed head adaptation, then run TRAIN-only LOPO

## Status and the nonnegotiable baseline

Windows v0.18.1 completed native GPU training on 96 trimmed official EPIC training clips (P02/P03/P04), two epochs, learning rate 0.0001. Its one-shot P05/P06 sliding-window comparison gave equal-participant changes of **−0.116667** in joint verb–noun agreement and **−0.063483** in internal temporal mAP. Those are large regressions, not proof of successful fine-tuning. **Reject the v0.18 adapted head; preserve the official pretrained TSM and its accepted v0.9.1 video/weights.** The clip-level training loss fell, but training loss is not cross-video accuracy. User Windows reports are authoritative; the source ZIP contains neither raw videos nor new neural weights.

P05 and P06 have been repeatedly inspected and belong to the official EPIC training split, which the original TSM was pretrained on. They MUST NOT be used for additional parameter selection. No independent held-out benchmark score is established by this release.

## Root-cause hypotheses and verification

- **Insufficient supervision:** prior training used 32 selected trimmed clips from each of just three videos, 96 total, with a 397-output verb+noun head. The new coverage analyzer computes the actual distinct training verb, noun and joint-pair labels in the 96 sampled clips versus up to 96 class-diverse clips per video. Different clips can share class labels; report actual coverage.
- **Training-inference mismatch:** adaptation used trimmed EPIC annotations with eight sampled RGB frames; the production detector uses overlapping 4-second windows at 2-second stride, which may straddle multiple actions. New LOPO comparisons use sliding-window inference on heldout **TRAIN** participants.
- **Aggressive updates and forgetting:** two epochs at 1e-4 on limited data may alter class decisions too strongly. A fixed, conservative candidate uses one epoch at 1e-5, label smoothing 0.1 and quadratic anchoring to the original head. This is a research hypothesis; it is NOT guaranteed to improve results.
- **Transfer and imbalance:** three participant groups are not enough to establish reliable generalization, especially for rare EPIC classes. Expansion within three videos cannot replace more diverse independent data.

## Source verification first

Run from a fresh PowerShell window:

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_110_VERIFY_V190_SOURCE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'v0.19 source gate failed' }
```

This runs the 36 new v0.19 tests and the legacy v0.18.1 source and EPIC split-integrity gates. Source tests do not establish native CUDA success of the new optional experiment.

## Offline evidence (no GPU and no downloads)

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
foreach ($script in @(
  'RUN_111_READ_ONLY_HEAD_POSTMORTEM_V190_FRESH_WINDOWS_CMD.cmd',
  'RUN_112_FREEZE_TRAIN_ONLY_LOPO_V190_FRESH_WINDOWS_CMD.cmd',
  'RUN_113_AUDIT_HEAD_DIAGNOSTICS_V190_FRESH_WINDOWS_CMD.cmd'
)) {
  & ".\$script"
  if ($LASTEXITCODE -ne 0) { throw "Failed: $script" }
}
& .\RUN_116_OPEN_FAILURE_DASHBOARD_V190_FRESH_WINDOWS_CMD.cmd
```

The postmortem checks the actual v0.18 native fit and development receipts, candidate SHA256, plan provenance and corrected-versus-introduced counts **without reopening P05/P06 annotations**. It never rewrites those reports. The class-coverage atlas and plan use P02/P03/P04 labels only, with original media/checkpoint/annotation hashes verified. Outputs (all write-once):

- `reports/v190/head_failure_postmortem.json`
- `reports/v190/training_coverage_and_bias.json`
- `reports/v190/train_only_lopo_head_plan.json`
- `reports/v190/head_failure_diagnostics.html`

If a source file or an existing report has changed, the process refuses to overwrite the frozen evidence. Back up the original before troubleshooting; do not delete historical reports to make a test pass.

## Optional train-only GPU cross-validation

Only after the atlas and plan have passed their audit, run *one* fold at a time:

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_114_OPT_IN_TRAIN_ONLY_LOPO_V190_FRESH_WINDOWS_CMD.cmd P02
if ($LASTEXITCODE -ne 0) { throw 'P02 train-only LOPO failed' }
& .\RUN_115_AUDIT_TRAIN_ONLY_LOPO_V190_FRESH_WINDOWS_CMD.cmd
```

Enter `LOPO` at the explicit prompt. Then, in fresh sessions, run the same `RUN_114` command for `P03` and `P04` individually. These commands require the existing official NVIDIA CUDA runtime, FFmpeg, all existing media, the immutable v0.15 manifest, and pinned official TSM code. They train on two P02/P03/P04 participants and score the third against its **original full-video model report**; no P05/P06/P01 data are used in the experiment. Each fold writes isolated candidate weights under `weights/actionlens_v190` and a per-fold report under `reports/v190`. No automatic production promotion is implemented.

Each fold compares joint-pair agreement, true error corrections versus introduced errors, and **internal** temporal mAP on the original four-second/two-second-window protocol. The audit checks all available fold receipts, hashes and disjointness. It reports incomplete folds without pretending that the full experiment has finished.

**Do not rerun P05/P06 validation to choose this model**. If all three train-only folds show promising gains, first expand the independent assessment cohort and freeze a genuinely uninspected test; only then may adaptation be considered for promotion. The original TSM, output MP4s, datasets, old training weights and existing metrics must remain unchanged.

## Development and native verification status

- Linux/container source and synthetic tests: run at packaging; native Windows CUDA LOPO remains user-side acceptance.
- Train-only recipe: immutable, no interpretation as independent evidence due to the original TSM having seen EPIC train.
- v0.18 native head: user-confirmed failed experiment; never silently promoted.
- A stronger backbone or trainable last ResNet block would require a separate VRAM and regression gate and much broader source data. It is NOT part of v0.19.
