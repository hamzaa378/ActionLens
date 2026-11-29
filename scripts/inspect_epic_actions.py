"""Inspect offline EPIC labels and measure baseline coverage (never inference)."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import run_baseline_diagnostic
from actionlens.video_probe import probe_video
from actionlens.foundation import find_epic_video
import shutil


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--video-id',default='P01_11')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs/v030_baseline/P01_11_baseline.json')
    p.add_argument('--duration',type=float,default=None,help='Verified FFprobe media duration (for offline fixture only)')
    p.add_argument('--split',choices=['train','validation'],default='validation')
    p.add_argument('--out',type=Path,default=ROOT/'reports/v040/P01_11_baseline_gt_overlap.json')
    a=p.parse_args()
    try:
        if a.duration is None:
            media=find_epic_video(ROOT,a.video_id)
            if not media:raise FileNotFoundError(f'Original video {a.video_id} not found')
            executable=shutil.which('ffprobe')
            if not executable:raise RuntimeError('FFprobe not on PATH')
            info=probe_video(media,executable)
            if info.get('probe_status')!='PROBED_UNVERIFIED':raise RuntimeError('FFprobe failed to validate source duration')
            duration=float(info['duration_seconds'])
        else:duration=a.duration
        report=run_baseline_diagnostic(ROOT,a.video_id,a.baseline,duration,a.split)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        s=report['annotation_coverage']
        print('EPIC_ACTION_DIAGNOSTIC: PASS (GT overlap only, NO action recognition)')
        print('VIDEO:',a.video_id,'GT actions:',s['gt_action_count'],'covered:',s['covered_gt_actions'])
        print('DISTINCT_PAIR_COVERAGE:',s['distinct_pair_coverage'])
        print('REPORT:',a.out)
        return 0
    except (FileNotFoundError,ValueError,KeyError,RuntimeError) as exc:
        print('EPIC_ACTION_DIAGNOSTIC: FAIL',exc,file=sys.stderr)
        return 2
if __name__=='__main__':sys.exit(main())
