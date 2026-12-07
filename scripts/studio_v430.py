import argparse,json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import studio_v430 as v, benchmark_v430 as benchmark

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['plan','render','audit','audit-plan','benchmark','fresh','edit','gui','encoding-study','batch-probe']);p.add_argument('--video',type=Path);p.add_argument('--base-job');p.add_argument('--job');p.add_argument('--ratio',type=float,default=.15);p.add_argument('--policies',nargs='+',choices=v.POLICIES,default=['reference']);p.add_argument('--force-render',action='store_true');p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto');p.add_argument('--no-detector',action='store_true');p.add_argument('--edit',type=Path);p.add_argument('--output');p.add_argument('--batch-size',type=int,default=4);p.add_argument('--samples',type=int,default=12);a=p.parse_args()
    try:
        if a.mode=='gui':
            from actionlens.desktop_v430 import launch;launch(ROOT);return 0
        if a.mode=='benchmark':r=benchmark.run(ROOT)
        elif a.mode=='batch-probe':
            from actionlens import batch_v430
            if not a.video or not a.output:p.error('--video and --output required')
            r=batch_v430.probe(ROOT,a.video,Path(a.output),a.device,a.batch_size,a.samples)
        else:
            if not a.video or not a.job:p.error('--video and --job required')
            if a.mode=='fresh':
                # Reuse the established full inference pipeline, with separately protected intermediate jobs.
                b=a.job+'_400';j=a.job+'_390';v.prev.job_path(ROOT,'v390',j);v.prev.job_path(ROOT,'v400',b);v.prev.job_path(ROOT,'v430_plans',a.job)
                if not (v.prev.job_path(ROOT,'v390',j)/'receipt.json').exists():v.prev.old.run_custom(ROOT,a.video,j,a.device,not a.no_detector)
                if not v.prev.job_path(ROOT,'v400',b).exists():v.prev.build(ROOT,a.video,j,b,.15,('reference',))
                r=v.prepare(ROOT,a.video,b,a.job,a.ratio)
            elif a.mode=='plan':
                if not a.base_job:p.error('--base-job required')
                r=v.prepare(ROOT,a.video,a.base_job,a.job,a.ratio)
            elif a.mode=='encoding-study':
                from actionlens import encoding_v430 as enc
                if len(a.policies)!=1:p.error('Select exactly one policy for encoding study')
                _,p0,report,_=v.audit_plan(ROOT,a.video,a.job);ff,fp=v.prev.require_video_tools();dest=v.prev.job_path(ROOT,'v430_encoding_studies',a.job);r=enc.study(a.video.resolve(),dest,report['plans'][a.policies[0]]['segments'],report['duration'],p0['ratio'],ff,fp)
            elif a.mode=='render':r=v.render(ROOT,a.video,a.job,a.policies,a.force_render)
            elif a.mode=='audit':r=v.audit(ROOT,a.video,a.job)
            elif a.mode=='audit-plan':r=v.audit_plan(ROOT,a.video,a.job)[0]
            else:
                if not a.edit or not a.output:p.error('--edit and --output required')
                r=v.edit(ROOT,a.video,a.job,a.edit,a.output)
        print(json.dumps(r,indent=2,allow_nan=False),flush=True);return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError) as e:print('V430_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
