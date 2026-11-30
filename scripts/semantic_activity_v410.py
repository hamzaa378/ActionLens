import argparse,sys,subprocess,webbrowser
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import semantic_activity_v410 as v

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['calibration','benchmark','reuse','audit','edit','human-overlap','gui']);p.add_argument('--video',type=Path);p.add_argument('--base-job');p.add_argument('--job');p.add_argument('--ratio',type=float,default=.15);p.add_argument('--policies',nargs='+',choices=v.POLICIES,default=['reference','task_aware']);p.add_argument('--edit',type=Path);p.add_argument('--output');p.add_argument('--human-spec',type=Path);a=p.parse_args()
    try:
        if a.mode=='gui':
            from actionlens.desktop_v410 import launch;launch(ROOT);return 0
        if a.mode=='calibration':r=v.calibration_report(ROOT)
        elif a.mode=='benchmark':r=v.benchmark(ROOT)
        elif a.mode=='human-overlap':
            if not a.human_spec:p.error('--human-spec required')
            r=v.human_overlap(v.read_json(a.human_spec))
        else:
            if not a.video or not a.job:p.error('--video and --job required')
            if a.mode=='audit':r=v.audit(ROOT,a.video,a.job)
            elif a.mode=='edit':
                if not a.edit or not a.output:p.error('--edit and --output required')
                r=v.render_edit(ROOT,a.video,a.job,a.edit,a.output)
            else:
                if not a.base_job:p.error('--base-job required')
                r=v.build(ROOT,a.video,a.base_job,a.job,a.ratio,a.policies)
        print(r,flush=True);return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError) as e:print('V410_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
