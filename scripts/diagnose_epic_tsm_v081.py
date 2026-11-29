"""Run read-only safe TSM diagnosis from any working directory."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from actionlens.tsm_checkpoint_diagnostics_v081 import inspect_checkpoint, save_report


def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'weights/epic100/tsm_rgb.ckpt')
    parser.add_argument('--repo', type=Path, default=ROOT/'tools/epic100_official_action_models')
    parser.add_argument('--report', type=Path, default=ROOT/'reports/v081/tsm_checkpoint_diagnostic.json')
    args=parser.parse_args()
    result=inspect_checkpoint(args.checkpoint, args.repo)
    save_report(args.report, result)
    print('V081_TSM_DIAGNOSIS:', result['status'])
    print('CHECKPOINT_SHA256:', result.get('checkpoint_sha256','N/A'))
    print('UNSAFE_GLOBALS_STATIC:', result.get('unsafe_globals_static',[]))
    print('FAILURE_KIND:', result.get('failure_kind','N/A'))
    print('BLOCKER_DETAIL:', result.get('blocker_detail','none'))
    print('NEXT_STEP:', result.get('next_step','none'))
    print('REPORT:', args.report)
    # Compatibility-blocked is a successful diagnosis, not a model readiness pass.
    return 0 if result['status'] not in ('MISSING_CHECKPOINT','PYTORCH_NOT_INSTALLED') else 2

if __name__ == '__main__':
    raise SystemExit(main())
