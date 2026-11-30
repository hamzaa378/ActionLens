# v0.36 — dense interaction-proxy timeline and summary preview

Uses five previously inspected additional-training videos, frozen v0.32 dense caches and v0.34/v0.35 lineage. No new weights, downloads, training, development scoring or promotion. No actual hand/object detection. Original reports and assets protected.

Install, run 184 (source gate), 185 (freeze and score), 186 (repeat CPU decode/scoring and byte-compare), 187 (HTML review). Requires completed Stage B and FFmpeg/FFprobe on PATH. Optional 188 with a frozen video ID (e.g. P21_01) renders a silent local MP4, not human-quality validated. The five videos are longer than some target inputs; no independent evaluation.

## Methods
- Fixed 0.7/0.2/0.1 center temporal fusion of 4/2/1-second clips at one-second stride. Midpoint Voronoi cells partition the video, extrapolating at edges. Boundaries are approximate.
- Candidate switches only when both neighbors agree on a different pair, current margin <=0.15, and that pair is in the current top-five with score >=45% of top-1. No labels used. Reference unchanged.
- One grayscale sample per second, 64x36. Positive lower-half minus global absolute pixel change is a coarse interaction cue, confounded by camera movement and lighting. No detected hands, boxes, or tracks.
- Merge contiguous identical pairs, length-weighted average confidence. Compare internal per-video class-aware temporal AP; labels used only post-hoc. Not official EPIC mAP.
- Compare reference confidence-only, reference diverse-motion, and candidate diverse-motion selectors. Split events into <=6-second chunks; greedy selection, 15% budget, >=1-second clips, max 80 clips, chronological nonoverlap. Diverse score .55 confidence + .15 clipped relative-motion/.10 + .20 diminishing pair diversity + .10 diminishing quarter diversity. May underfill. Heuristic, not learned semantic importance.
- Annotation-instance coverage and count at least half covered are diagnostics, not human-summary F1. Overlapping annotations count separately. Scores uncalibrated. No FPVSum claims.

## Outputs
reports/v360/plan.json binds source and rules. experiment/report.json, local_timeline.json, review.html, publication_aggregate.json, SHA256SUMS.txt created as a directory. Changed outputs rejected, no overwrite. Audit repeats original-frame decoding. Local files may contain IDs and prediction evidence; review aggregate only for public sharing. Optional previews/<video>/summary.mp4 and receipt.json are separate and overwrite-protected. Render duration may differ slightly due to frame granularity; actual duration is probed and checked within explicit tolerance.
