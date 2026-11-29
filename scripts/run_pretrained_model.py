"""CLI: real torchvision pretrained R3D-18 inference; no EPIC labels substituted."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.pretrained_video import run_model, ModelReadinessError

def main()->int:
    p=argparse.ArgumentParser(description='Pretrained Kinetics-400 R3D-18, NOT EPIC challenge-ready')
    p.add_argument('--video',type=Path,default=ROOT/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P01/videos/P01_11.MP4')
    p.add_argument('--max-windows',type=int,default=8,help='0=all windows; default=8')
    p.add_argument('--window',type=float,default=4)
    p.add_argument('--stride',type=float,default=2)
    p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    p.add_argument('--no-resume',action='store_true',help='Refuse to overwrite an existing progress journal; starts from scratch only when no journal exists')
    p.add_argument('--allow-download',action='store_true',help='Explicitly allow official torchvision weights network retrieval')
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/v050_pretrained')
    args=p.parse_args()
    try:
        report=run_model(ROOT,args.video,output_dir=args.output_dir,max_windows=args.max_windows,
                         window=args.window,stride=args.stride,device=args.device,allow_download=args.allow_download,resume=not args.no_resume)
    except (OSError,ValueError,ModelReadinessError) as exc:
        print('PRETRAINED_VIDEO_INFERENCE: BLOCKED '+str(exc),file=sys.stderr)
        return 2
    print('PRETRAINED_VIDEO_INFERENCE: PASS (GENERIC KINETICS, NOT EPIC LABELS)')
    print('DEVICE:',report['result']['device'])
    print('WINDOWS:',report['result']['window_count'])
    print('FULL_VIDEO:',report['result']['full_video_processed'])
    print('REPORT:',report['report_path'])
    return 0
if __name__=='__main__':raise SystemExit(main())
