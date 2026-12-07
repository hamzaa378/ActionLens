# ActionLens v0.46.0 — Guarded perception and accelerated export

Base: v0.45.0 HF1. Prior 541 managed-file fingerprints were verified; only version/readme/release notes are changed among prior managed files. No toolkit, driver, model, dependency, or dataset changes are performed by the installer. Previous result directories remain intact.

## Acceptance

From the permanent project folder in Windows PowerShell:

```powershell
& .\RUN_224_VERIFY_V460_QUICK_WINDOWS_CMD.cmd
```

15 new tests, 21 preserved v440 and 12 preserved v450 tests passed in portable Linux CPU execution. OWLv2 test uses a fixture model; actual upstream weights and NVENC are not available in the test environment. Full historical suite and native tests remain pending. `docs/V460_PORTABLE_RESULTS.json` records two complete synthetic ~10s grids, 58/58 guarded RGB matches, and exploratory bootstrap on the verified v450 report. No claim of accuracy gain or generalization.

## 1. Legacy/phase certification and guarded recognition

```powershell
$py = '.\.venv\Scripts\python.exe'
$script = '.\scripts\studio_v460.py'
$video = Join-Path (Get-Location).Path 'datasets\epic_kitchens\videos_download\EPIC-KITCHENS\P30\videos\P30_101.MP4'
$cert = '.\reports\v460\P30_101_decode_certificate.json'
& $py $script --mode certify --video $video --output $cert --limit 30
# For full grid, same output, no --limit. Resume is automatic; first 30 groups reused.
& $py $script --mode certify --video $video --output $cert
$sha = (Get-FileHash -LiteralPath $cert -Algorithm SHA256).Hash.ToLowerInvariant()
$job = 'P30_v460_guarded'
& $py $script --mode fresh --video $video --job $job --device cuda --certificate $cert --expected-sha $sha
```

Certification is expensive: both legacy and shared decoding for every group, checkpoint every ten groups, source hashing at checkpoints. It does not accelerate first-time certification. A partial certificate covers only its recorded windows. Subsequent guarded inference checks every returned crop against legacy SHA-256. Any missing/mismatched crop or shared failure falls back to the legacy decoder. Cached crops and full perception results may be reused. A certificate from a different source/FFmpeg binary/environment/grid is rejected. Certificate is locally generated evidence, not a signed certificate. Keep it and its digest. Legacy remains default when no certificate is supplied. The guard reduces decoding cost only for covered matching windows and does not reduce detector decoding or final encoding cost.

`fresh` directly produces a six-policy plan; use `--device cuda` and no `--no-detector` for intended full perception. All prior model assets and isolated MediaPipe detector must remain installed. `--no-detector` is available for explicit diagnostic runs only. Model inference remains sequential FP32. Re-run with same job and same certificate digest for resume; if a job lock survives abnormal termination inspect running processes before manually removing that specific lock.

## 2. Existing cached video and software render

```powershell
& $py $script --mode plan --video $video --base-job studio_20261130_180842_575523 --job P30_v460_cached
Invoke-Item '.\outputs\v460_plans\P30_v460_cached\review.html'
& $py $script --mode render --video $video --job P30_v460_cached --policy reference
```

Six policies preserved. Searchable action timeline, chapter view, existing overlay, interval preview and edits. The old renderer is unchanged and can reuse audited historical v400–v440 outputs. v460 outputs are not added to the old historical index; GPU exports are deliberately separate and never reused as software outputs. Native browser/Tk interactive acceptance pending. `RUN_225_OPEN_V460_STUDIO_FRESH_WINDOWS_CMD.cmd` opens the software plan/render UI. Guarded decoder and optional GPU export use CLI.

## 3. Explicit GPU export and matched comparison

```powershell
& $py $script --mode export --video $video --plan-version v440 --job P30_101_v440_20261201_151633 --policy reference --output-job P30_v460_gpu_compare --hardware --compare
```

Actual preflight and candidate render; on preflight/encode/validation failure the legacy software pipeline runs. Report records requested/actual encoder, reason, duration, geometry, FPS, full decode hashes, stream endpoint differences and encode seconds. NVENC validation requires FPS within 1% (minimum 0.05 fps tolerance) and A/V start/end differences <=0.10/0.15s. Software fallback records FPS deviation rather than rejecting solely on average-FPS metadata, but still checks duration, geometry, streams and endpoints. If software fails the export is blocked. Matched single-pass CPU/GPU comparison runs only if NVENC accepted. SSIM/PSNR compare common output prefix, not source or subjective quality. Endpoint checks do not prove audio synchronization. Output folder is `outputs/v460_exports/<output-job>`; no overwrite. Use unique names for repeat studies.

## 4. Resumable local OWLv2 inference

Provisioning opt-in, pinned model revision and Safetensors SHA. ~620 MB weights, no automatic dependency installation. Check that model dependencies work in the existing venv without modifying it:

```powershell
& $py -c "import torch, transformers; from transformers import Owlv2Processor, Owlv2ForObjectDetection; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
$bundle = '.\weights\v450_owlv2_pinned'
if (!(Test-Path -LiteralPath $bundle)) { & $py $script --mode owl-provision --bundle $bundle --authorize-download }
& $py $script --mode owl-dense --video $video --plan-version v440 --job P30_101_v440_20261201_151633 --bundle $bundle --output-job P30_owl_pilot --device cuda --samples 12
```

If imports fail, don't upgrade existing packages blindly. Use an isolated environment (e.g. create `tools/v460_owl_env`, install CUDA-compatible PyTorch and Transformers there, verify imports, then use its python executable for owl-dense; upstream version compatibility must be checked). No CUDA extension compilation required. For dense inference choose new output job `P30_owl_dense`, omit `--samples`, use `--stride 1` (all existing sampled detector timestamps, approximately 1 Hz; not every source frame). The model loads once, each input image is extracted locally and deleted after inference. Checkpoint every five frames, verified resume; all rows bound to source/plan/model/environment and sampled timestamps. This is object detection, not ground truth or pretrained contact-state recognition. No automatic detector replacement. Pretrained 100 Days of Hands execution is not implemented; earlier external contact import contract is retained.

## 5. Fusion ablation and training diagnostic

```powershell
$objects = '.\outputs\v460_objects\P30_owl_pilot\report.json'
$sha = (Get-FileHash -LiteralPath $objects -Algorithm SHA256).Hash.ToLowerInvariant()
$report = '.\reports\v460\P30_owl_pilot_fusion.json'
& $py $script --mode fusion --video $video --plan-version v440 --job P30_101_v440_20261201_151633 --objects $objects --expected-sha $sha --output $report
$sha = (Get-FileHash -LiteralPath $report -Algorithm SHA256).Hash.ToLowerInvariant()
& $py $script --mode score-fusion --video $video --job P30_101_v440_20261201_151633 --spec $report --expected-sha $sha --output '.\reports\v460\P30_owl_pilot_score.json'
& $py $script --mode bootstrap --output '.\reports\v460\v450_participant_bootstrap.json'
```

Ablation keeps original labels for high-margin predictions; uncertain anchors use original top-five candidates, at least 85% of reference score, exact noun aliases and nearby detector evidence; temporal consensus is optional. No new summary policies, no automatic promotion. Training scoring is a separate invocation bound to the prior verified cohort, frozen prediction SHA and annotation SHA; not independent validation. Synthetic scoring adapter test passed; real native scoring still pending. Bootstrap is participant-cluster resampling, only five previously inspected participants. No significance claim. Independent evaluation adapters and blind review support v460 plans via `freeze-eval`, `score-eval`, `blind-review`, `collect-ratings`; see existing v440 protocol, restrictions unchanged.

## 6. Scope and limitations

Actual full-cohort certification, real fresh native CUDA acceptance, real OWLv2 weights, contact-model integration, independent annotation evaluation and human ratings remain incomplete. No new detector accuracy or summary quality is claimed. Software remains default. No driver or CUDA cleanup needed for current functionality. The evidence collection script copies only small JSON/CSV/TXT reports (not videos/weights) from explicitly selected v460 folders.
