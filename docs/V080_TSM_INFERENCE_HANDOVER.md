# ActionLens v0.8.0: EPIC-KITCHENS-100 TSM integration

## Existing verified baseline
Windows v0.7.0: 139 source regression tests, 281 R3D-18 windows and actual MP4 export PASS. 84.2304 seconds of P01_11 selected. Post-hoc distinct-pair coverage: 37.6623% (not action classification accuracy). Legacy research source cloned and local official-link checkpoint 93 MB downloaded. Archive plausible, local SHA recorded, no published official checksum.

## v0.8.0 files
- `src/actionlens/epic_tsm_v080.py`: weights-only checkpoint reader, tensor mapping gate, image preprocessing, official TSM import and logits extraction.
- `scripts/run_epic_tsm_v080.py`: safe survey and opt-in 8/full clip inference. No ground-truth annotation read during inference; only official `EPIC_100_*_classes.csv` used for names.
- `scripts/evaluate_epic_tsm_v080.py`: independent POST-HOC held-out EPIC evaluation using validation annotations. Never run during prediction/selection.
- `RUN_35` through `RUN_39`: fresh Windows launchers.

## Windows execution, from fresh PowerShell
```powershell
Set-Location "$env:USERPROFILE\Downloads\ActionLens"
& .\RUN_39_VERIFY_V080_FOUNDATION_FRESH_WINDOWS_CMD.cmd
& .\RUN_35_TSM_SAFE_TENSOR_SURVEY_FRESH_WINDOWS_CMD.cmd
# If survey reports SAFE_TENSORS_INSPECTED_NOT_MODEL_INFERENCE:
& .\RUN_36_EPIC_TSM_8_WINDOWS_FRESH_WINDOWS_CMD.cmd
# Only if 8-window trial passes:
& .\RUN_37_EPIC_TSM_FULL_VIDEO_FRESH_WINDOWS_CMD.cmd
& .\RUN_38_EVALUATE_EPIC_TSM_FRESH_WINDOWS_CMD.cmd
```

## Security and compatibility gates
- `torch.load(..., weights_only=True)` only. No `weights_only=False`, `pickle.load`, implicit global allowlisting, automatic model downloads, or silent partial weight loads.
- Only `git remote origin` pointing at official EPIC repo accepted for real inference. Review source before importing third-party Python code.
- Model architecture: TSM RGB ResNet50, 8 segments, dropout 0.7, shift div 8. RGB preprocessing: shorter side 256, 224 center crop, means **and standard deviations** `[.485,.456,.406]` from official checkpoint config.
- Native experimental adapter expects **exactly 397 combined logits** (97 verbs then 300 nouns) and an exact prefix-only weight mapping. This is a compatibility hypothesis until validated on the specific research checkpoint and source. Nonmatching architectures are blocked. Never report a PASS on a partially initialized model.
- The official checkpoint is a legacy PyTorch Lightning `.ckpt`, so the weights-only safe loader or modern torchvision import may block. Inspect `reports/v080/tsm_weights_only_survey.json` and `reports/v080/tsm_inference_status.json` and handle the **specific** blocker; do not disable safe deserialization or silently swap in generic labels.
- Inference scores represent verb/noun joint probability products and boundaries derived from input-window strides, not accurate frame-level localization. FPVSum still needs a separate summarization-specific evaluation.

## File provenance and output discipline
`outputs/v080_epic_tsm/*` are created only if actual pretrained inference runs. `*_tsm_detections.jsonl` includes a provenance sidecar. `reports/v080/*` contains checkpoint and post-hoc metric reports. No original videos or downloaded weights enter release ZIPs. `weights`, `datasets`, `tools`, `.venv`, `outputs`, and reports remain protected by the updater.

## Next work
Depending on the real checkpoint survey, build a verified legacy-to-weights-only converter in a disposable isolated environment (only with trust review), or adapt the exact official Lightning wrapper key layout to a native TSM state. Then verify model/ground-truth independence, 8-window inference, full-video detection and action mAP. Add proper temporal boundary refinement and FPVSum evaluation later.

## v0.33.0 — Bounded storage and decoding proxy pilot

Preserves all official media, checkpoints, reports and old releases. Requires completed v320 audit. Fixed training videos P22_103 (HEVC) and P24_07 (H.264), 48 evenly spaced complete anchors each, 4/2/1s contexts. Baseline replay must match v320 probabilities within 1e-4 with no top1 or top5-set changes. Silent H.264 proxies: 720p30 CRF22 capped rate 2M, 480p30 CRF24 capped rate 800k. Each encode checks space for original-size cap plus 10 GiB reserve; output cap approximate, metadata must match duration within 0.15 s, expected dimensions, fps and codec. Failed partials preserved; no originals replaced. A completed proxy must have matching SHA-256 and receipt; completed sample predictions can be reused. Interrupted sample inference restarts only that sample set. The pilot measures paired midpoint recognition for fixed original4s, short2s, long70, actual derivative size, encode time and combined decode/inference time. Sparse samples do NOT provide temporal mAP. No development scoring, independent test, promotion, or new weights. No automated cleanup; proxies add storage until originals can be archived separately.

Windows: RUN_173_VERIFY_V330_SOURCE_FRESH_WINDOWS_CMD.cmd, RUN_174_FREEZE_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd, RUN_175_RUN_PROXY_PILOT_V330_FRESH_WINDOWS_CMD.cmd. Output reports/v330/proxy_pilot_result.json.
