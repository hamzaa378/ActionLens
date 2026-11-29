"""Start a local, offline, non-ML preview summary on an existing video."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.video_baseline import summarize,VideoPipelineError


def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('video',nargs='?',type=Path,default=ROOT/'datasets/custom_videos/development/actionlens_smoke_30s.mp4')
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/v030_baseline')
    p.add_argument('--ratio',type=float,default=.15)
    p.add_argument('--sample-fps',type=float,default=1.0)
    a=p.parse_args()
    try:
        result=summarize(a.video.resolve(),a.output_dir.resolve(),ratio=a.ratio,sample_fps=a.sample_fps)
        print('VIDEO_BASELINE: PASS (NOT action-aware or challenge compliant)')
        print('HIGHLIGHT_VIDEO:',result['video'])
        print('BASELINE_JSON:',result['json'])
        print('DIAGNOSTICS:',result['report'])
        return 0
    except (VideoPipelineError,ValueError,OSError) as error:
        print('VIDEO_BASELINE: FAIL',str(error),file=sys.stderr)
        return 2
if __name__=='__main__':sys.exit(main())
