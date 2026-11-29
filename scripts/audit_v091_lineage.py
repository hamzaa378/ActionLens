"""Read-only model/selection/evaluation lineage; unlike a summary importer, no GT is used."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.evidence_v091 import audit, EvidenceError
from actionlens.epic_tsm_v080 import write_json_atomic


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--video-id',default='P01_11')
    p.add_argument('--strict',action='store_true',help='require MP4 and post-hoc evaluation')
    p.add_argument('--verify-mp4',action='store_true')
    a=p.parse_args()
    report=ROOT/f'reports/v091/{a.video_id}_lineage_audit.json'
    try:
        data=audit(ROOT,video_id=a.video_id,require_complete=a.strict,verify_movie=a.verify_mp4 or a.strict)
        write_json_atomic(report,data)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        print('V091_LINEAGE_AUDIT: BLOCKED',str(exc),file=sys.stderr)
        return 2
    print('V091_LINEAGE_AUDIT:',data['status'])
    print('REPORT:',report)
    if data.get('source_windows'):
        print('SOURCE_WINDOWS:',data['source_windows'],'ACTIONS:',data['predicted_actions'])
        print('SELECTED_SECONDS:',data['selected_seconds'],'BUDGET:',data['video_budget_seconds'])
    print('OFFICIAL_CHALLENGE_READY: False (video label and independent benchmark still outstanding)')
    return 0

if __name__=='__main__':raise SystemExit(main())
