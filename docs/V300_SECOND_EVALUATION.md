# Second-batch evaluation

## v0.30.0 — Frozen second-batch CPU evaluation
Reuses the exact nine v0.27 policies on verified P10_01, P13_09, P14_09 (training) and P15_08, P16_01 (fresh development). No GPU, downloads, prompts, training or selection. Locks v290 plan, audit, cache and train coverage hashes; separates roles and uses shared coarse anchors for recognition. Internal macro AP, pooled tIoU .3 event counts, per-video boundary errors and train-only class sparsity diagnostics. Run RUN_159 source gate, RUN_160 freeze, RUN_161 evaluation, RUN_162 audit. Reports in reports/v300. Preserves prior receipts; no overwrite on mismatch. Real-data Windows evaluation pending. EPIC-100 TRAIN footage is not an independent test of pretrained TSM.

The five-video IDs are intentionally pinned to the user-verified second batch; other cohort configurations are rejected. Reports include the original v270 event metrics; no new scores are claimed by source tests.
