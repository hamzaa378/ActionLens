import argparse,json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import studio_v460 as v, guarded_decode_v460 as guard, export_v460 as export, objects_v460 as objects, fusion_v460 as fusion, evaluation_v460 as ev, models_v450 as pinned
from actionlens.training_cohort_v160 import file_digest,read_json,write_report

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['certify','fresh','plan','audit-plan','render','audit','edit','export','owl-provision','owl-dense','fusion','score-fusion','freeze-eval','score-eval','blind-review','collect-ratings','bootstrap','gui']);p.add_argument('--video',type=Path);p.add_argument('--job');p.add_argument('--base-job');p.add_argument('--plan-version',choices=['v440','v460'],default='v460');p.add_argument('--ratio',type=float,default=.15);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--no-detector',action='store_true');p.add_argument('--certificate',type=Path);p.add_argument('--expected-sha');p.add_argument('--limit',type=int,default=0);p.add_argument('--output',type=Path);p.add_argument('--output-job');p.add_argument('--policies',nargs='+',choices=v.POLICIES);p.add_argument('--reviewer',default='R01');p.add_argument('--seed',type=int,default=42);p.add_argument('--policy',choices=v.POLICIES,default='reference');p.add_argument('--hardware',action='store_true');p.add_argument('--compare',action='store_true');p.add_argument('--bundle',type=Path);p.add_argument('--authorize-download',action='store_true');p.add_argument('--stride',type=int,default=1);p.add_argument('--samples',type=int,default=0);p.add_argument('--objects',type=Path);p.add_argument('--spec',type=Path);p.add_argument('--truth',type=Path);a=p.parse_args()
    try:
        if a.mode=='gui':
            from actionlens.desktop_v460 import launch;launch(ROOT);return 0
        if a.mode=='owl-provision':v.require(a.bundle,'--bundle required');r=pinned.provision(a.bundle,a.authorize_download)
        elif a.mode=='bootstrap':
            from actionlens import statistics_v460 as stats
            v.require(a.output,'--output required');r=stats.run(ROOT/'reports/v450/experiment',a.output)
        elif a.mode=='collect-ratings':
            from actionlens import review_v460 as review
            v.require(a.spec and a.truth and a.output,'--spec --truth --output required');r=review.collect(a.spec,a.truth,a.output)
        elif a.mode=='freeze-eval':v.require(a.spec and a.output,'--spec --output required');r=ev.freeze(ROOT,a.spec,a.output)
        elif a.mode=='score-eval':v.require(a.spec and a.output and a.expected_sha,'--spec --output --expected-sha required');r=ev.score(ROOT,a.spec,a.expected_sha,a.output,a.truth)
        else:
            v.require(a.video and a.video.is_file(),'--video required');a.video=a.video.resolve()
            if a.mode=='certify':
                v.require(a.output,'--output required');ff,fp=v.prev.require_video_tools();meta=v.prev.probe_video(a.video,fp);r=guard.certificate(a.video,meta,ff,a.output,a.limit);r={k:x for k,x in r.items() if k!='rows'};r['certificate_sha256']=file_digest(a.output)
            else:
                v.require(a.job,'--job required')
                if a.mode in ('fresh','plan'):
                    v.require(a.mode!='plan' or a.base_job,'--base-job required');r=v.prepare(ROOT,a.video,a.base_job if a.mode=='plan' else None,a.job,a.ratio,a.device,not a.no_detector,a.certificate,a.expected_sha)
                elif a.mode=='render':r=v.render(ROOT,a.video,a.job,tuple(a.policies or [a.policy]))
                elif a.mode=='audit':r=v.audit(ROOT,a.video,a.job)
                elif a.mode=='audit-plan':r=v.audit_plan(ROOT,a.video,a.job)[0]
                elif a.mode=='blind-review':
                    from actionlens import review_v460 as review
                    v.require(a.output,'--output required');r=review.pack(ROOT,a.video,a.job,a.reviewer,a.seed,a.output)
                elif a.mode=='edit':v.require(a.spec and a.output_job,'--spec --output-job required');r=v.edit(ROOT,a.video,a.job,a.spec,a.output_job)
                elif a.mode=='export':v.require(a.output_job,'--output-job required');r=export.export(ROOT,a.video,a.job,a.policy,a.output_job,a.plan_version,a.hardware,a.compare)
                elif a.mode=='owl-dense':v.require(a.bundle and a.output_job,'--bundle --output-job required');r=objects.run(ROOT,a.video,a.job,a.bundle,a.output_job,a.plan_version,'cuda' if a.device=='auto' else a.device,a.stride,a.samples)
                elif a.mode=='score-fusion':v.require(a.output and a.spec and a.expected_sha,'--output --spec --expected-sha required');r=fusion.score_training(ROOT,a.video,a.spec,a.expected_sha,a.output)
                elif a.mode=='fusion':v.require(a.output,'--output required');r=fusion.run(ROOT,a.video,a.job,a.plan_version,a.objects,a.expected_sha,a.output)
        print(json.dumps(r,indent=2,allow_nan=False));return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError,AttributeError) as e:print('V460_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
