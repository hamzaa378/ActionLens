import argparse,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens.semantic_summary_v380 import run,render
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['run','audit','preview']);p.add_argument('--video');p.add_argument('--policy',default='coherent_fused');a=p.parse_args()
    try:
        if a.mode=='preview':print(render(ROOT,a.video,a.policy))
        else:
            r=run(ROOT,a.mode);print(r['status']);print(r['aggregate'])
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError) as e:
        print('V380_BLOCKED:',e,file=sys.stderr);raise SystemExit(2)
