import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens.interaction_timeline_v360 import run,render_preview
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=('run','audit','preview'));p.add_argument('--video');a=p.parse_args()
    try:
        if a.mode=='preview':
            if not a.video:raise ValueError('Specify a frozen training video ID')
            r=render_preview(ROOT,a.video);print(r)
        else:
            r=run(ROOT,a.mode);print('V360:',r['status']);print(r['aggregate']);print('REPORT:',ROOT/'reports/v360/experiment')
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:
        print('V360_BLOCKED:',e,file=sys.stderr);raise SystemExit(2)
