# Public snapshot — v0.41.0 HF1 development candidate

This is a flat repository-root snapshot for GitHub, not the private Windows installer. Copy repository files into a working clone, preserving its .git directory and any independently maintained files. The new source is additive, and includes historical launch scripts, tests, configs, docs and aggregate findings. The private Stage A research fixture is replaced with the previously published synthetic fixture and its matching tests. Absolute historical Windows user path was generalized. Existing reproducibility guards retain historical video IDs and expected digests; no raw data or local outputs are included.

Verified: private v0.40 source lineage (454 managed files); new v0.41 portable tests (17), previous focused tests (135), and synthetic audio rendering/editing. Native v0.41 benchmark and GUI acceptance are pending. No new domain-specific detector, independent EPIC/FPVSum score or human validation. No automatic promotion.

Do not publish any downloaded datasets, model checkpoints, raw caches, personal recordings, or local reports. No new license selected; review third-party and dataset/model terms before distribution. Nothing has been pushed.

HF1 fixes the Windows file URI failure observed in test_review (15/16 passed on the original Windows gate); native HF1 verification pending. Preliminary findings unchanged.
