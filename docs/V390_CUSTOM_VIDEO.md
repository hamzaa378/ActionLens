# v0.39.0: Custom video and quality-aware summary candidates

Local jobs are separate from frozen research experiments. This is a kitchen-domain TSM system, not general open-vocabulary video understanding. No labels, model fitting or downloads occur in custom jobs. The original center_long70 recognition and reference_diverse_motion summary are retained by default. Select coherent_motion, quality_aware or quality_balanced explicitly for experimental rendering. The fixed 15% cap is enforced by the v0.38 renderer. Input: one video stream, MP4/MOV/MKV, 10–1200 seconds; recommended first-person kitchen footage of 2–10 minutes. Model decoder compatibility, nonstandard aspect ratios, variable frame rates and rotation metadata need further native testing. The MediaPipe worker resizes to 640x360 and may distort non-16:9 input. It is optional (--no-detector) and uses the exact previously verified v0.37 detector plan and environment. Requires the installed TSM checkpoint, pinned official repository revision with unchanged tracked files, class lists, FFmpeg/FFprobe, NumPy, PyTorch. No new downloads. CUDA recommended. CPU fallback supported in code, not native tested.

## Windows
From the existing ActionLens installation (after applying the cumulative ZIP):
```
RUN_197_VERIFY_V390_SOURCE_FRESH_WINDOWS_CMD.cmd
RUN_198_RUN_V390_QUALITY_FRESH_WINDOWS_CMD.cmd
RUN_199_AUDIT_V390_QUALITY_FRESH_WINDOWS_CMD.cmd
RUN_200_CUSTOM_V390_FRESH_WINDOWS_CMD.cmd --video "C:\path\video.mp4" --job demo39 --device auto --policy reference_diverse_motion
RUN_201_AUDIT_CUSTOM_V390_FRESH_WINDOWS_CMD.cmd --video "C:\path\video.mp4" --job demo39
```
Open `outputs/v390/demo39/review.html` in your browser and `summary.mp4` in a local player. Browser support for original video containers/codecs varies; the MP4 summary remains separately playable. Report, review, source/summary hash, plan, prediction and optional detection caches are local/private. Never upload raw source footage, raw caches or HTML containing a local file path to GitHub. Jobs are immutable after completion; same job name + identity can resume interrupted recognition every 25 anchors. A crash during final artifact publication can leave a partial job, in which case use a new job ID. No automatic deletion or recovery of existing outputs. A stale lock requires manual confirmation no process is active before removing it. The audit checks integrity, not prediction correctness.

## Research
The benchmark uses only the fixed, previously inspected five-video training cohort and v0.36–v0.38 evidence with pinned SHA-256 fingerprints. It scores four policies after selection, using train annotations only. `reports/v390/experiment` is immutable and replay-audited. Neither new candidate is promoted. Both emphasize whole predicted events (fraction of the run retained), confidence and diversity, with a soft low-confidence penalty. Quality-first gives more weight to confidence; balanced gives more to novelty. Both are developer-selected exploratory heuristics, not calibrated or learned. Annotation overlap is not human highlight F1. Offline structural results use the supplied cached timelines but no official noun vocabulary or labels; native scoring is required.

Camera-motion compensation, robust object identity tracking, arbitrary-duration budgets, dedicated desktop UI and independent human/benchmark evaluation remain future work. No GitHub publication until v0.40 verification, per project direction.
