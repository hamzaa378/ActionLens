# v0.50D: staged project-held-out validation

This cumulative stage preserves the successful v0.49 factorized and equal-scale controls. v0.50A/B were negative recognition results; v0.50C established useful structural summary trade-offs, not human quality. Do not rerun those experiments. This release implements an evaluation protocol rather than reporting an improvement.

## Default preflight (no expensive computation)

Run `RUN_239_VERIFY_V500D_QUICK_WINDOWS_CMD.cmd`, then `RUN_240_HELDOUT_PREFLIGHT_V500D_WINDOWS.ps1` in the existing ActionLens folder. The latter inventories official EPIC-100 validation video IDs, existing local media in the canonical downloads layout, prior v320 roles and report/output filenames. It writes an inventory JSON and a checksummed evidence ZIP. Missing metadata or absence of eligible local video is a **blocked evaluation**, not a failed install or a successful evaluation. Do not download data automatically. Selection is deterministic: prefer no participant overlap with official training metadata, then sort by video ID, at most one video per participant, max 3 videos and 1,800 1-second anchors. Local availability and budget make this a convenience sample, not a representative cohort. A filename is not authenticated dataset provenance; verify origin and prior exposure before proceeding.

## Explicitly authorized staged experiment

Only after inspecting the inventory, checking origin and confirming that the selected participants have not been inspected in previous ActionLens work, run the following from the project folder. Use the actual preflight inventory path. `--max-videos 1` is a low-cost pilot; use the same frozen protocol for the complete evaluation, do not tune after scoring. Remove the override to select up to three videos. The final protocol records actual selection, budget, source hashes, code fingerprints and model fingerprint. Training is a single final factorized fit on the five verified development caches; confidence calibration is fit using existing v500b outer-fold raw predictions and development labels. No validation labels are used during fitting or prediction. A declaration is not independently verified provenance.

```powershell
$ErrorActionPreference = 'Stop'
$python = '.\.venv\Scripts\python.exe'
$script = '.\scripts\research_v500d.py'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$inventory = (Get-ChildItem '.\reports\v500d\inventory_*\inventory.json' | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
$inventorySha = (Get-FileHash -LiteralPath $inventory -Algorithm SHA256).Hash.ToLowerInvariant()
$job = Join-Path (Get-Location).Path ('reports\v500d\heldout_' + (Get-Date -Format yyyyMMdd_HHmmss_fff))
& $python $script freeze --folder $job --inventory $inventory --inventory-sha $inventorySha --confirm-unused --max-videos 1
if ($LASTEXITCODE -ne 0) { throw 'Freeze blocked' }
$protocolSha = (Get-FileHash "$job\protocol.json" -Algorithm SHA256).Hash.ToLowerInvariant()
# Review protocol.json before explicitly authorizing inference.
& $python $script predict --folder $job --protocol-sha $protocolSha --authorize-inference
if ($LASTEXITCODE -ne 0) { throw 'Prediction blocked' }
$predictionSha = (Get-FileHash "$job\predictions.json" -Algorithm SHA256).Hash.ToLowerInvariant()
# Scoring is separate, with frozen SHA values. Do not change policy based on this result.
& $python $script score --folder $job --protocol-sha $protocolSha --predictions-sha $predictionSha
if ($LASTEXITCODE -ne 0) { throw 'Score blocked' }
$zip = Join-Path (Split-Path -Parent (Get-Location).Path) ('ActionLens_V050D_Heldout_Evidence_' + (Get-Date -Format yyyyMMdd_HHmmss_fff) + '.zip')
& $python $script bundle --folder $job --output $zip
if ($LASTEXITCODE -ne 0) { throw 'Evidence blocked' }
```

Prediction uses existing pinned TSM and three historical time scales; no additional detector or model downloads. Missing cache generation requires explicit `--authorize-inference`; otherwise incomplete cache is rejected. The cache is checkpointed every 25 anchors, and full existing caches in the same frozen protocol are reused. On interruption, rerun the same predict command with the same job and original protocol SHA; if an orphan lock exists, check that no inference process remains before manually removing only that lock. Maximum 5,400 clip calls for an uninterrupted 1,800-anchor run; interruption can repeat up to 24 unsaved anchors. Native decode/inference may take significant time, and no runtime guarantee is made. There is no reuse of unverified older prediction caches for newly selected participants. No encoding. Scoring revalidates source/cache fingerprints and replays summary plans before reading validation labels. Outputs: fixed ground-truth-supported class metrics, confidence reliability, local temporal mAP, paired descriptive participant-bootstrap interval (only >=3 participants), summary annotation coverage and structural measures. Not official challenge scoring. No automatic promotion.

For human review of an existing frozen prediction job:

```powershell
& $python $script review --folder $job --predictions-sha $predictionSha --video PXX_YY --output "$job\review_01" --reviewer reviewer01
```

Replace the placeholder with a selected video. Open the generated review HTML and supply the matching local video. Keep the private mapping hidden from the reviewer. Import ratings separately using `collect --folder "$job\review_01" --ratings <ratings-json> --output <new-json>`. Browser preview is approximate and checks duration, not the actual file hash; no fabricated ratings are generated. To evaluate human importance against an independent benchmark, obtain legitimate annotations and use the existing normalized FPVSum interval adapter; it is not part of this run.

## Limitations

A project-held-out evaluation is **not necessarily independent of pretrained TSM training**. The official train-participant overlap flag is only a metadata diagnostic; the pretrained checkpoint exposure and all prior project usage have not been independently authenticated. `independent_test=false` throughout. The exact 15% budgets are interval budgets, not encoded video guarantees. Contact recognition, targeted OWLv2 acquisition and pre-truncation NMS remain separate experiments; they are not implemented in this stage. No human quality claim, official benchmark claim, or production promotion. Existing dataset, weight, report, environment and output folders are protected by the installer.

## v0.50D HF1 — EPIC identifier compatibility

Fix the stage-D inventory, participant exclusion, media lookup and selected-video scoring paths for EPIC identifiers with two, three or four ASCII-digit video suffixes (including P02_1000). Historical fingerprinted modules remain unchanged. The selected-video reader retains the existing Action representation and rejects mismatched participants, invalid time intervals and out-of-vocabulary class IDs. The expanded staged fixture covers a four-digit training ID and a four-digit validation ID through freeze, prediction and score. Portable tests: 18/18 stage D, 101/101 combined v470–v500d. Native metadata and held-out performance remain unverified. Run RUN_239_VERIFY_V500D_QUICK_WINDOWS_CMD.cmd and RUN_240_HELDOUT_PREFLIGHT_V500D_WINDOWS.ps1 only; no new inference is authorized.

## v0.50D HF2 — variable-width EPIC identifiers

Remove the fixed video suffix-width restriction in the stage-D validator: two ASCII digits for the participant, an underscore, and one or more ASCII digits for the video suffix. Exact metadata IDs and leading zeros are preserved; no filename aliasing or normalization. Apply the same grammar to metadata, selected-video scoring, local media lookup and historical filename exposure scanning. Metadata parsing now reports the filename and CSV line on a malformed row; invalid metadata and participant mismatches still fail closed. Historical fingerprinted modules remain unchanged. Portable focused tests: 22/22; combined recent v470–v500d: 105/105. Synthetic staged inventory, freeze, prediction and score cover a single-digit held-out ID and mixed-width training metadata. Native metadata inventory and held-out performance remain unverified. Run RUN_239_VERIFY_V500D_QUICK_WINDOWS_CMD.cmd and RUN_240_HELDOUT_PREFLIGHT_V500D_WINDOWS.ps1 only; no new inference is authorized.
