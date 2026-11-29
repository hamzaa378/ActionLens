"""v0.8.4 exact TSM loading gate, using the existing restricted official adapter.

This CLI never executes inference or uses EPIC validation annotations. It only
imports the pinned research model after an explicit user opt-in at the launcher.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from actionlens.epic_tsm_v080 import (
    CLASSES, TSMCompatibilityError, load_official_tsm, safe_checkpoint,
    sha256_file, summarize_state, write_json_atomic,
)
from actionlens.epic_tsm_v083_gate import audit_classifier_state
from run_epic_tsm_v080 import model_origin

# These are the hashes observed in the user's independently obtained v0.8.1
# diagnostic. They pin this local run, NOT an authenticated upstream signature.
CHECKPOINT_SHA256 = 'b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c'
SOURCE_COMMIT = 'e8e1a791944305c33adef09a966c51c0dfef0d38'


def verify(checkpoint: Path, repo: Path, *, report: Path | None = None, device: str = 'cpu') -> dict:
    if report is None:
        report = ROOT / 'reports/v084/tsm_strict_compatibility.json'
    result = {
        'release': '0.8.4', 'status': 'NOT_RUN',
        'checkpoint': str(checkpoint), 'source_repo': str(repo), 'device': device,
        'checkpoint_loading': 'weights_only=True',
        'strict_state_loading': True, 'weights_modified': False,
        'ground_truth_used': False, 'real_video_inference': False,
        'warning': 'Locally pinned SHA256 and commit are reproducibility guards, not an official authenticity proof. '
                   'Official research code is imported only after explicit approval.',
    }
    t0 = time.monotonic()
    try:
        if device != 'cpu':
            raise TSMCompatibilityError('Use CPU for checkpoint compatibility gate; use RUN_36 for CUDA video inference')
        origin = model_origin(repo)
        result['official_source_commit'] = origin['commit']
        if origin['commit'] != SOURCE_COMMIT:
            raise TSMCompatibilityError('Official model source commit differs from v0.8.1 audited checkout; review it before running')
        digest = sha256_file(checkpoint)
        result['checkpoint_sha256'] = digest
        if digest != CHECKPOINT_SHA256:
            raise TSMCompatibilityError('Checkpoint SHA256 differs from v0.8.1 audited local file; refusing unreviewed replacement')
        state = safe_checkpoint(checkpoint)
        summary = summarize_state(state)
        result['tensor_count'] = summary['tensor_count']
        result['scalar_tensor_count'] = summary['scalar_tensor_count']
        heads = summary['candidate_classifier_heads']
        result['checkpoint_classifier_heads'] = heads
        if not any(h['shape'] == [CLASSES, 2048] for h in heads):
            raise TSMCompatibilityError('397x2048 official classifier head not present')

        # Returns only after exact-prefix mapping and load_state_dict(strict=True).
        # Reuse this existing gate: no missing, unexpected or uninitialized keys.
        model, prefix = load_official_tsm(repo, state, device=device)
        result['prefix_removed'] = prefix
        result['model_class'] = type(model).__name__
        result['eval_mode'] = not bool(model.training)
        result['model_state_key_count'] = len(model.state_dict())
        result['classifier_audit'] = audit_classifier_state(model, state, prefix)
        result.update(status='STRICT_MODEL_STATE_MATCHED',
                      next_step='Run RUN_36_EPIC_TSM_8_WINDOWS_FRESH_WINDOWS_CMD.cmd to test actual GPU video inference.')
    except (TSMCompatibilityError, RuntimeError, OSError, ValueError, ImportError, FileNotFoundError) as exc:
        result.update(status='STRICT_MODEL_COMPATIBILITY_BLOCKED',
                      blocker_type=type(exc).__name__, blocker=str(exc)[:5000],
                      next_step='Inspect reports/v084/tsm_strict_compatibility.json; do not use strict=False or weights_only=False.')
    finally:
        result['elapsed_seconds'] = round(time.monotonic() - t0, 3)
        write_json_atomic(report, result)
    return result


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'weights/epic100/tsm_rgb.ckpt')
    p.add_argument('--repo', type=Path, default=ROOT / 'tools/epic100_official_action_models')
    p.add_argument('--report', type=Path, default=ROOT / 'reports/v084/tsm_strict_compatibility.json')
    args = p.parse_args()
    report = verify(args.checkpoint, args.repo, report=args.report)
    print('V084_TSM_STRICT_GATE:', report['status'], flush=True)
    print('REPORT:', args.report, flush=True)
    if report['status'] != 'STRICT_MODEL_STATE_MATCHED':
        print('BLOCKER:', report.get('blocker'), flush=True)
        return 2
    print('CLASSIFIER:', report['classifier_audit']['registered_weight_key'], flush=True)
    print('STATE_TENSORS:', report['model_state_key_count'], flush=True)
    print('REAL_EPIC_VIDEO_INFERENCE: NOT_YET_RUN', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
