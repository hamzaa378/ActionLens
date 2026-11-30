import argparse,sys,subprocess,webbrowser
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import intelligence_v400 as v
from actionlens import custom_video_v390 as old

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['fresh','reuse','audit','benchmark','benchmark-audit','blind','ratings','holdout','gui']);p.add_argument('--video',type=Path);p.add_argument('--base-job');p.add_argument('--job');p.add_argument('--ratio',type=float,default=.15);p.add_argument('--policies',nargs='+',choices=v.POLICIES,default=['reference','balanced']);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--no-detector',action='store_true');p.add_argument('--reviewer',default='R01');p.add_argument('--seed',type=int,default=42);p.add_argument('--pack',type=Path);p.add_argument('--holdout-files',nargs='+',type=Path);a=p.parse_args()
    try:
        if a.mode=='gui':
            from actionlens.desktop_v400 import launch;launch(ROOT);return 0
        if a.mode.startswith('benchmark'):
            r=v.benchmark(ROOT,'audit' if a.mode.endswith('audit') else 'run');print(r['status']);print(r['aggregate']);return 0
        if a.mode=='ratings':
            if not a.pack:p.error('--pack required')
            print(v.collect_ratings(a.pack));return 0
        if a.mode=='holdout':
            if not a.holdout_files:p.error('--holdout-files required')
            print(v.holdout_plan(ROOT,a.holdout_files));return 0
        if not a.job:p.error('--job required')
        if a.mode=='blind':print(v.blind_pack(ROOT,a.job,a.reviewer,a.seed));return 0
        if not a.video:p.error('--video required')
        if a.mode=='audit':print(v.audit(ROOT,a.video,a.job));return 0
        if not a.base_job:p.error('--base-job required')
        if a.mode=='fresh':old.run_custom(ROOT,a.video,a.base_job,a.device,not a.no_detector)
        print(v.build(ROOT,a.video,a.base_job,a.job,a.ratio,a.policies));return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError) as e:print('V400_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
