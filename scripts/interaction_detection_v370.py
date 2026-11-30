import argparse,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens.interaction_detection_v370 import run,render
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('run','audit','preview'),required=True);p.add_argument('--video');a=p.parse_args()
    try:
        if a.mode=='preview':
            if not a.video:raise ValueError('Specify a frozen training video')
            print(render(ROOT,a.video))
        else:
            r=run(ROOT,a.mode);print(r['status']);print(r['aggregate'])
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError) as e:
        print('V370_BLOCKED:',e,file=sys.stderr);raise SystemExit(2)
