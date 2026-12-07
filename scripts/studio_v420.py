import argparse,sys,subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import studio_v420 as v, domain_models_v420 as models, evaluation_v420 as ev

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['fresh','reuse','audit','edit','gui','retrospective','train-objects','train-interaction','freeze-eval','score-eval','score-train-job','prepare-labels']);p.add_argument('--video',type=Path);p.add_argument('--base-job');p.add_argument('--job');p.add_argument('--ratio',type=float,default=.15);p.add_argument('--policies',nargs='+',choices=v.POLICIES,default=['reference','adaptive']);p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto');p.add_argument('--no-detector',action='store_true');p.add_argument('--domain',type=Path);p.add_argument('--contact',type=Path);p.add_argument('--train-prior',action='store_true');p.add_argument('--force-render',action='store_true',help='Disable exact rendered-byte reuse for comparison');p.add_argument('--spec',type=Path);p.add_argument('--output');p.add_argument('--epochs',type=int,default=3);p.add_argument('--samples-per-video',type=int,default=12);p.add_argument('--authorize-train',action='store_true');p.add_argument('--edit',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--plan-sha256');p.add_argument('--truth',type=Path);a=p.parse_args()
    try:
        if a.mode=='gui':
            from actionlens.desktop_v420 import launch;launch(ROOT);return 0
        if a.mode=='retrospective':r=v.retrospective(ROOT)
        elif a.mode=='prepare-labels':
            if not a.output:p.error('--output required')
            from actionlens.label_pack_v420 import prepare
            r=prepare(ROOT,Path(a.output),a.samples_per_video)
        elif a.mode.startswith('train-'):
            if not a.spec or not a.output:p.error('--spec and --output required')
            r=models.train(a.spec,Path(a.output),a.mode[6:],a.device if a.device!='auto' else 'cpu',a.epochs,a.authorize_train)
        elif a.mode=='freeze-eval':
            if not a.spec or not a.output:p.error('--spec and --output required')
            r=ev.freeze(ROOT,a.spec,Path(a.output))
        elif a.mode=='score-eval':
            if not a.plan or not a.plan_sha256 or not a.output:p.error('--plan, --plan-sha256 and --output required')
            r=ev.score(ROOT,a.plan,a.plan_sha256,Path(a.output),a.truth)
        else:
            if not a.video or not a.job:p.error('--video and --job required')
            if a.mode=='audit':r=v.audit(ROOT,a.video,a.job)
            elif a.mode=='score-train-job':
                if not a.output:p.error('--output required')
                r=ev.score_train_job(ROOT,a.video,a.job,Path(a.output))
            elif a.mode=='edit':
                if not a.edit or not a.output:p.error('--edit and --output required')
                r=v.edit(ROOT,a.video,a.job,a.edit,a.output)
            else:
                if a.mode=='fresh':
                    # One command; intermediate jobs have separate immutable IDs.
                    b390=a.job+'_390';b400=a.job+'_400';v.prev.job_path(ROOT,'v390',b390);v.prev.job_path(ROOT,'v400',b400);v.prev.job_path(ROOT,'v420',a.job)
                    v.custom.run_custom(ROOT,a.video,b390,a.device,not a.no_detector);v.prev.build(ROOT,a.video,b390,b400,.15,('reference',));a.base_job=b400
                if not a.base_job:p.error('--base-job required for reuse')
                device=a.device
                if device=='auto':
                    import torch
                    device='cuda' if torch.cuda.is_available() else 'cpu'
                r=v.build(ROOT,a.video,a.base_job,a.job,a.ratio,a.policies,device,a.domain,a.contact,a.train_prior,not a.force_render)
        print(json.dumps(r,indent=2,allow_nan=False),flush=True);return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError) as e:print('V420_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
