"""Convert EPIC GT segments into supervision windows (not predictions)."""
from __future__ import annotations
import argparse,sys,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions
from actionlens.action_windows import make_action_windows,write_window_csv
from actionlens.video_probe import probe_video
from actionlens.foundation import find_epic_video


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--video-id',default='P01_11')
    p.add_argument('--split',choices=['train','validation'],default='validation')
    p.add_argument('--duration',type=float)
    p.add_argument('--window',type=float,default=4.)
    p.add_argument('--stride',type=float,default=2.)
    a=p.parse_args()
    try:
        duration=a.duration
        if duration is None:
            video=find_epic_video(ROOT,a.video_id);exe=shutil.which('ffprobe')
            if not video or not exe:raise FileNotFoundError('Original video and FFprobe required unless --duration provided')
            info=probe_video(video,exe)
            if info.get('probe_status')!='PROBED_UNVERIFIED':raise ValueError('Invalid FFprobe output')
            duration=float(info['duration_seconds'])
        actions=read_actions(ROOT/'datasets/epic_kitchens/annotations_source'/f'EPIC_100_{a.split}.csv',a.video_id)
        rows=make_action_windows(actions,duration,window=a.window,stride=a.stride)
        dst=ROOT/'datasets/processed/video_metadata'/f'{a.video_id}_{a.split}_gt_windows.csv'
        write_window_csv(rows,dst)
        print('ACTION_WINDOWS: PASS ground-truth-derived labels, NOT model predictions')
        print('WINDOWS:',len(rows),'MATCHED:',sum(r['label_status']=='GT_MATCH' for r in rows),'REPORT:',dst)
        return 0
    except (ValueError,FileNotFoundError,RuntimeError) as exc:
        print('ACTION_WINDOWS: FAIL',exc,file=sys.stderr);return 2
if __name__=='__main__':sys.exit(main())
