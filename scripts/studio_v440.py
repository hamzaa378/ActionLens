import argparse,json,sys,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import studio_v440 as v, benchmark_v440 as benchmark
from actionlens.training_cohort_v160 import file_digest,write_report,read_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['plan','fresh','render','audit','audit-plan','benchmark','edit','gui','decode-probe','encoding-study','open-vocab','contact-import','freeze-eval','score-eval','blind-review','collect-ratings']);p.add_argument('--video',type=Path);p.add_argument('--base-job');p.add_argument('--job');p.add_argument('--ratio',type=float,default=.15);p.add_argument('--policies',nargs='+',choices=v.POLICIES,default=['reference']);p.add_argument('--force-render',action='store_true');p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto');p.add_argument('--no-detector',action='store_true');p.add_argument('--edit',type=Path);p.add_argument('--output');p.add_argument('--spec',type=Path);p.add_argument('--truth',type=Path);p.add_argument('--expected-sha');p.add_argument('--model-dir',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--images',type=Path,nargs='+');p.add_argument('--hardware',action='store_true');p.add_argument('--reviewer',default='R01');p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    try:
        if a.mode=='gui':
            from actionlens.desktop_v440 import launch;launch(ROOT);return 0
        if a.mode=='benchmark':r=benchmark.run(ROOT)
        elif a.mode in ('freeze-eval','score-eval'):
            from actionlens import evaluation_v440 as ev
            if not a.spec or not a.output:p.error('--spec and --output required')
            r=ev.freeze(ROOT,a.spec,Path(a.output)) if a.mode=='freeze-eval' else ev.score(ROOT,a.spec,a.expected_sha,Path(a.output),a.truth)
        elif a.mode=='collect-ratings':
            from actionlens import review_v440 as review
            if not all((a.spec,a.truth,a.output)):p.error('--spec review pack folder --truth ratings JSON --output required')
            r=review.collect(a.spec,a.truth,Path(a.output))
        elif a.mode=='open-vocab':
            from actionlens import external_perception_v440 as ex
            if not all((a.model_dir,a.manifest,a.images,a.output)):p.error('--model-dir --manifest --images --output required')
            r=ex.infer_images(a.model_dir,a.manifest,a.images,Path(a.output),'cpu' if a.device=='auto' else a.device)
        else:
            if not a.video:p.error('--video required')
            if a.mode=='decode-probe':
                from actionlens import decode_v440 as dec
                if not a.output:p.error('--output required')
                out=Path(a.output);v.require(not out.exists(),'Probe exists');ff,fp=v.prev.require_video_tools();meta=v.prev.probe_video(a.video,fp);d=meta['duration_seconds'];h=file_digest(a.video);groups=[]
                for c in (min(4.,d/4),d/2,max(2.,d-4.)):
                    windows=[(max(0.,c-w/2),min(d,c+w/2)) for w in (4.,2.,1.)];groups.append(dec.probe(a.video,windows,meta,ff))
                v.require(file_digest(a.video)==h,'Source changed');r={'status':'V440_SHARED_DECODE_PROBE_NO_PROMOTION','source_sha256':h,'groups':groups,'legacy_seconds':sum(x['legacy_seconds'] for x in groups),'shared_seconds':sum(x['shared_seconds'] for x in groups),'all_rgb_exact':all(all(x['rgb_exact']) for x in groups),'automatic_promotion':False};write_report(out,r)
            else:
                if not a.job:p.error('--job required')
                if a.mode in ('plan','fresh'):
                    if a.mode=='plan' and not a.base_job:p.error('--base-job required')
                    r=v.prepare(ROOT,a.video,a.base_job if a.mode=='plan' else None,a.job,a.ratio,a.device,not a.no_detector)
                elif a.mode=='render':r=v.render(ROOT,a.video,a.job,a.policies,a.force_render)
                elif a.mode=='audit':r=v.audit(ROOT,a.video,a.job)
                elif a.mode=='audit-plan':r=v.audit_plan(ROOT,a.video,a.job)[0]
                elif a.mode=='contact-import':
                    from actionlens import external_perception_v440 as ex
                    if not a.spec or not a.output:p.error('--spec and --output required')
                    v.require(not Path(a.output).exists(),'Output exists');_,pp,rr,frames=v.audit_plan(ROOT,a.video,a.job);r=ex.import_contact(read_json(a.spec),pp['source_sha256'],frames);write_report(Path(a.output),r)
                elif a.mode=='encoding-study':
                    from actionlens import quality_v440 as enc
                    if len(a.policies)!=1:p.error('Select one policy')
                    _,pp,rr,_=v.audit_plan(ROOT,a.video,a.job);ff,fp=v.prev.require_video_tools();r=enc.study(a.video.resolve(),v.prev.job_path(ROOT,'v440_encoding_studies',a.job),rr['plans'][a.policies[0]]['segments'],rr['duration'],pp['ratio'],ff,fp,a.hardware)
                elif a.mode=='blind-review':
                    from actionlens import review_v440 as review
                    if not a.output:p.error('--output required')
                    r=review.pack(ROOT,a.video,a.job,a.reviewer,a.seed,Path(a.output))
                else:
                    if not a.edit or not a.output:p.error('--edit and --output required')
                    r=v.edit(ROOT,a.video,a.job,a.edit,a.output)
        print(json.dumps(r,indent=2,allow_nan=False),flush=True);return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError) as e:print('V440_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
