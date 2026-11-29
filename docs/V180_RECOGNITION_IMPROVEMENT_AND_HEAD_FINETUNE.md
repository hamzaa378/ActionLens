# ActionLens v0.18.0 — Recognition error atlas and guarded TSM classifier-head fine-tuning

## Baseline and research decision

The installed original EPIC-100 RGB TSM checkpoint is protected and stays the production baseline. v0.15 trained a 9-feature top-five reranker on P02/P03/P04. It gained only **one** net prediction across **83** eligible P05/P06 windows. v0.17 training-only leave-one-participant-out experiments found one net correction for the original and participant-balanced alternatives; the rank/score-only alternative found none. No method was promoted. Those are not unbiased benchmark scores.

This release adds a different type of experiment: a **supervised classifier-head fine-tune** with the rest of the TSM ResNet50/temporal-shift backbone frozen. Unlike top-five reranking, the adapted 97-verb/300-noun logits can potentially change predictions even when the correct joint action was absent from the former top five. It might also overfit or degrade accuracy. No improvement is claimed in advance.

## Data and provenance

- Requires the **existing immutable v0.15 protocol** at `datasets/manifests/actionlens_v150_locked_protocol.json` and the official `EPIC_100_train.csv`.
- The exact training participants remain P02, P03 and P04 (one previously locked video each). P05 and P06 are development-only. P01 and EPIC validation never enter fitting.
- Requires unmodified SHA-verified original `outputs/v080_epic_tsm/{video_id}_tsm_windows.json` for each training video, exact strict checkpoint, pinned official model source commit, and original videos in the existing dataset folder.
- The `atlas` diagnostic uses only the three locked training videos. Its class error counts are midpoint-aligned on overlapping original inference windows, not an independent benchmark.
- The frozen training plan chooses up to 32 trimmed action annotations **per training video**, deterministically by temporal position, excluding actions over 12 seconds, without choosing by predictions or development performance. It includes SHA256 digests for all media and metadata. Training order interleaves participants.

## Frozen training configuration

- Strict model construction: official EPIC TSM RGB, 8 frames, ResNet50, 397 concatenated verb+noun outputs. Base loaded using `torch.load(..., weights_only=True)` and `load_state_dict(..., strict=True)`.
- Exactly one 397-output `torch.nn.Linear` classifier head must be found; otherwise training stops rather than guessing a parameter group.
- Only this linear head has `requires_grad=True`. Base backbone remains frozen and in evaluation mode, including BatchNorm running statistics.
- Fixed configuration: 2 epochs, AdamW, learning rate `1e-4`, weight decay `1e-4`, batch size 1, gradient clipping 1.0, random seed 180, single crop, no training-time augmentation. A future controlled ablation must use a separate frozen protocol rather than reusing P05/P06 to choose parameters.
- Loss: verb cross-entropy plus noun cross-entropy. No class reweighting, and no validation labels used for updates.
- Saves **only the trained head** under `weights/actionlens_v180/tsm_head_<plan-hash>.pt`, with a JSON fit receipt under `reports/v180`. The protected `weights/epic100/tsm_rgb.ckpt` is never overwritten.
- The model is reconstituted from the original strict checkpoint and the candidate head for one-shot P05/P06 evaluation. Reports compare original and candidate on the **same original 4-second, stride-2-second windows** with midpoint-aligned pair agreement and the existing internal temporal mAP scorer.

## Fresh Windows PowerShell workflow

Start in the permanent installation folder every time:

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"

& .\RUN_102_VERIFY_V180_SOURCE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Regression failure' }

& .\RUN_103_TRAIN_ONLY_ERROR_ATLAS_V180_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Atlas failure' }

& .\RUN_104_FREEZE_HEAD_PLAN_V180_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Training plan failure' }

& .\RUN_105_AUDIT_HEAD_PLAN_V180_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Training plan audit failure' }

& .\RUN_108_OPEN_RECOGNITION_ATLAS_V180_FRESH_WINDOWS_CMD.cmd
```

Review `reports/v180/recognition_error_dashboard.html`, `train_only_recognition_atlas.json` and `tsm_head_training_plan.json` **before** choosing the GPU experiment.

Optional one-shot model training (explicit `FIT` authorization; 8 GB VRAM requires native verification):

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_106_OPT_IN_GPU_HEAD_FINETUNE_V180_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Experimental head-only CUDA training failed; base unaffected' }
```

Then optionally run the **one-shot** native development comparison (explicit `DEV` authorization):

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_107_OPT_IN_DEV_EVAL_V180_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Experimental development evaluation failed; base unaffected' }
```

This step does **not** fit or select weights from development labels, and does **not** change the selected highlight video.

## Safety and limitations

- The new **source-only** regression suite and synthetic fixtures passed on the developer's container. We do not have the original multi-GB EPIC training videos, GPU or checkpoint in that container; **native Windows CUDA fine-tuning and P05/P06 evaluation are unverified** until run locally.
- If the model does not expose precisely one 397-way linear head, the training command stops. We do not partially load the original checkpoint, use `strict=False`, or silently fall back to different architecture.
- Any CUDA out-of-memory or FFmpeg error stops that invocation. Training artifacts will only be saved after the complete run; the original checkpoint and old reports remain unchanged.
- Local P05/P06 development has already been examined several times. Do **not** treat it as independent. Do not repeatedly change learning rates or epochs based on its result. A new participant-disjoint external evaluation cohort is needed before any generalization claim.
- The official EPIC TSM pretrained weights already saw EPIC training participants. Disjoint participant groups in the current train-split experiments are good bookkeeping for *new fitting*, not independent evaluation of the original backbone.
- This phase is video *action recognition*, not spatial bounding-box object detection. Objects are noun categories.
- The native head-only trainer processes single clips sequentially and has no download operations; no model backbone updates or new training datasets are fetched.
- The ZIP contains no pretrained model weights or downloaded videos, and the incremental installer protects `datasets/`, `weights/`, `outputs/`, `reports/`, `tools/`, `_state/`, `.venv/`, and existing custom configuration.

## Exit criteria for v0.18

1. `RUN_102` confirms regression suite and split integrity.
2. Atlas and training-plan reports are reproducible via `RUN_105`.
3. Optional native `RUN_106` produces a separate candidate head and a training receipt; **TRAIN loss only is not success**.
4. Optional `RUN_107` reports original vs candidate paired P05/P06 recognition accuracy, corrected/introduced errors, and internal temporal mAP without promoting anything.
5. An independent, previously unseen evaluation cohort remains outstanding regardless of the outcome. If the head-only model fails, move to a broader training set and controlled partial-backbone fine-tuning with fixed protocols.
