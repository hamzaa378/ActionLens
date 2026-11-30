import argparse,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens.custom_video_v390 import run_custom,audit_custom,benchmark,POLICIES

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['custom','audit','benchmark','benchmark-audit']);p.add_argument('--video',type=Path);p.add_argument('--job');p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--no-detector',action='store_true');p.add_argument('--policy',choices=POLICIES,default='reference_diverse_motion');a=p.parse_args()
    try:
        if a.mode in ('benchmark','benchmark-audit'):
            r=benchmark(ROOT,a.mode);print(r['status']);print(r['aggregate'])
        else:
            if a.video is None or not a.job:p.error('--video and --job required')
            print(run_custom(ROOT,a.video,a.job,a.device,not a.no_detector,a.policy) if a.mode=='custom' else audit_custom(ROOT,a.job,a.video))
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError) as e:
        print('V390_BLOCKED:',e,file=sys.stderr);return 2
    return 0
if __name__=='__main__':raise SystemExit(main())
