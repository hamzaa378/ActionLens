# ActionLens v0.16.0 — Real EPIC training data preparation and opt-in batch inference

**Purpose:** make the v0.15 train-only top-five reranker and correctness calibrator trainable on *real* additional videos. This release **does not** fit weights, fine-tune TSM or demonstrate increased accuracy. It adds official train-split cohort planning, explicit immutable participant allocation, bounded original-footage acquisition, single-video full-length GPU inference, a strict five-report audit and export to the existing v0.15 frozen protocol.

## Data discipline

1. The cohort planner reads ONLY `participant_id` and `video_id` from official `EPIC_100_train.csv`; it never consults verb, noun, timestamps, or evaluation results to select candidates. `EPIC_100_validation.csv` is read **only** for an optional video-ID exclusion check. Participant `P01` is excluded entirely because `P01_11` was repeatedly used for exploratory diagnostics.
2. Five unique participants are needed: 3 train and 2 development. Participants are preferentially sorted by local-video availability and ID (not observed labels), and the draft can be reviewed/edited before locking. The locked cohort may **not** be overwritten to chase a favorable result.
3. Checkpoint source is still the original EPIC-100 TSM, locally SHA256 pinned; official research source must be `https://github.com/epic-kitchens/C1-Action-Recognition-TSN-TRN-TSM` at commit `e8e1a791944305c33adef09a966c51c0dfef0d38`. Model outputs are accepted only if they use 8 RGB frames, resize short side 256, crop 224, the checkpoint-specific mean and standard deviation `[0.485,0.456,0.406]`, and 4s windows/2s stride.
4. The original model may have been trained on the EPIC training corpus; therefore train/dev splits of *that same corpus* cannot establish independent generalization of the backbone or action-recognition stack. They are useful for **development of the learned postprocessor**, but final validation requires untouched participants/videos and ideally a newly locked independent evaluation cohort.
5. The checksum is local integrity evidence, not an official checkpoint authenticity signature. Never claim official XR challenge action mAP or highlight F1 from these development diagnostics.

## Fresh Windows session: metadata, plan, lock

```powershell
$ErrorActionPreference = 'Stop'
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_89_VERIFY_V160_SOURCE_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Source verification failed' }
& .\RUN_90_EPIC_TRAIN_COHORT_PLAN_V160_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Official EPIC train-split annotations unavailable or invalid' }
notepad .\reports\v160\training_cohort_draft.json
```

If the official training annotation clone is missing, execute `RUN_02_ACQUIRE_METADATA_FRESH_WINDOWS_CMD.cmd` from a fresh Windows session, review its output, and re-run `RUN_90`. **No media downloads are triggered by either verification or cohort planning.**

The draft shows 3 train and 2 development IDs, explicitly tied to *EPIC_100_train* and local checkpoint SHA. Review it and modify video IDs only if you can verify they belong to the indicated train split. Lock exactly once:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_91_LOCK_TRAIN_COHORT_V160_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Cohort lock failed' }
& .\RUN_95_AUDIT_TRAIN_COHORT_V160_FRESH_WINDOWS_CMD.cmd
```

Enter `LOCK` to authorize the irreversible cohort selection. The protected lock is saved under `datasets/manifests/actionlens_v160_cohort_lock.json` and is never overwritten. The audit will initially show missing media/predictions, which is expected.

## Media acquisition: at most one large original video per explicit request

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_92_EPIC_TRAIN_VIDEO_PLAN_V160_FRESH_WINDOWS_CMD.cmd
```

The plan inspects the official downloader and split/checksum metadata without downloading anything. If a chosen train video is missing, optionally run:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_93_OPTIONAL_DOWNLOAD_ONE_TRAIN_VIDEO_V160_FRESH_WINDOWS_CMD.cmd
```

Enter `DOWNLOAD` only if the rights, network and disk space are adequate. The wrapper requests only ONE missing original video through the official Git-cloned downloader, checks its Git origin, and refuses to synthesize metadata or silently substitute a validation video. Repeat only as needed. Official original videos may each consume multiple GiB. A downloader exit code of zero does not substitute for actual FFprobe/media integrity verification in the model inference stage.

## Single-video, full temporal coverage with the verified GPU checkpoint

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_94_TSM_INFER_ONE_TRAIN_VIDEO_V160_FRESH_WINDOWS_CMD.cmd
```

Enter `INFER`. Each invocation processes at most one available, selected training video, saves a resumable `.partial.json` journal, and produces a fully validated `outputs/v080_epic_tsm/<video_id>_tsm_windows.json`. It will never overwrite an existing invalid final output. It reuses v0.8.4's official restricted TSM inference and retains the old v0.9/v0.10 accepted MP4. Re-run one video at a time until all five are complete. The Windows 8 GB GPU limit applies; no new architectures or weights are downloaded in this operation.

After each run:

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_95_AUDIT_TRAIN_COHORT_V160_FRESH_WINDOWS_CMD.cmd
Get-Content .\reports\v160\training_data_status.json -Raw
```

**Ready status:** `READY_TO_FREEZE_V150_PROTOCOL` with five complete official checkpoint+source+preprocessing-matched reports and zero rejected predictions. A draft, partial journal or 8-window pilot is not enough.

## Freeze and train v0.15 learned components

```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_96_FREEZE_V150_TRAIN_PROTOCOL_V160_FRESH_WINDOWS_CMD.cmd
if ($LASTEXITCODE -ne 0) { throw 'Training manifest cannot be frozen' }
& .\RUN_85_TRAIN_RERANKER_V150_FRESH_WINDOWS_CMD.cmd 'datasets\manifests\actionlens_v150_locked_protocol.json'
if ($LASTEXITCODE -ne 0) { throw 'Train-only fit failed' }
& .\RUN_86_SCORE_DEVELOPMENT_V150_FRESH_WINDOWS_CMD.cmd 'datasets\manifests\actionlens_v150_locked_protocol.json'
if ($LASTEXITCODE -ne 0) { throw 'Participant-disjoint development scoring failed' }
& .\RUN_87_AUDIT_RERANKER_V150_FRESH_WINDOWS_CMD.cmd 'datasets\manifests\actionlens_v150_locked_protocol.json'
if ($LASTEXITCODE -ne 0) { throw 'Reproducibility audit failed' }
```

Training requires `TRAIN` confirmation, separate development scoring requires `DEV`. Weights are new JSON learned postprocessors under `weights/actionlens_v150`; the official TSM `.ckpt` stays unchanged. Report paired joint-action agreement, error corrections vs regressions, macro F1, temporal mAP, Brier/ECE, and participant IDs. No automatic promotion and no fabricated holdout confidence intervals.

## Follow-on diagnostic gates if v0.15 does not improve

- **Wrong verb/noun (dominant error):** stratify top-1 and top-5 accuracy by participant, class support and task; inspect confusion matrices; train TSM head/backbone only on permitted training footage; compare same participant-disjoint cohort.
- **Ground truth missing from top five:** the reranker cannot recover these by construction. Consider improved RGB sampling (8/16 frames), temporal jitter/crop augmentation, stronger pretrained backbone (resource preflight), or true supervised fine-tuning.
- **Boundary errors:** evaluate start/end absolute error, tIoU 0.1–0.5, precision, recall, class-aware mAP and the distribution of long/short actions. Train a boundary detector only on training action boundaries.
- **Score reliability:** fit calibrator only on train participants, compare Brier/ECE and risk–coverage on dev and a later untouched cohort; calibrated correctness is not action-class probability.
- **End-use quality:** evaluate ~15% highlight duration, distinct action coverage, original audio/visual continuity, and FPVSum human-highlight agreement as a separate task.

The v0.9.1 EPIC output (84.051s H.264/AAC), all old reports, v0.10 labeled video and v0.15 research summaries are **protected**. No modifications to the original checkpoint, source video, or previous outputs are permitted by this update.
