import argparse,json,sys,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from actionlens import studio_v440 as studio, hardware_v450 as hw, models_v450 as models, decode_v450 as dec, benchmark_v450 as benchmark, recognition_v450 as rec, semantics_v440 as sem
from actionlens.training_cohort_v160 import canonical_sha,file_digest,read_json,write_report

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['benchmark','preflight','encoding-study','decode-probe','owl-provision','owl-frames','owl-infer','sequence-probe','ratings-aggregate']);p.add_argument('--video',type=Path);p.add_argument('--job');p.add_argument('--output',type=Path);p.add_argument('--pack',type=Path);p.add_argument('--bundle',type=Path);p.add_argument('--ratings',type=Path,nargs='+');p.add_argument('--objects',type=Path);p.add_argument('--expected-sha');p.add_argument('--samples',type=int,default=12);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--authorize-download',action='store_true');a=p.parse_args()
    try:
        if a.mode=='benchmark':r=benchmark.run(ROOT)
        elif a.mode=='ratings-aggregate':
            from actionlens import human_v450 as human
            studio.require(a.ratings and a.output and not a.output.exists(),'Ratings and new output required');r=human.aggregate([read_json(x) for x in a.ratings]);r['input_sha256']=[file_digest(x) for x in a.ratings];write_report(a.output,r)
        elif a.mode=='owl-provision':r=models.provision(a.bundle,a.authorize_download)
        elif a.mode=='owl-infer':r=models.infer(a.pack,a.bundle,a.output,a.device)
        elif a.mode=='preflight':
            ff,_=studio.prev.require_video_tools();r=hw.preflight(ff)
            if a.output:studio.require(not a.output.exists(),'Output exists');write_report(a.output,r)
        else:
            studio.require(a.video and a.video.is_file(),'Video required');ff,fp=studio.prev.require_video_tools();h=file_digest(a.video)
            if a.mode=='decode-probe':
                studio.require(a.output and not a.output.exists(),'New output required');meta=studio.prev.probe_video(a.video,fp);d=meta['duration_seconds'];groups=[]
                for c in (min(4.,d/4),d/2,max(2.,d-4.)):
                    windows=[(max(0.,c-w/2),min(d,c+w/2)) for w in (4.,2.,1.)];groups.append(dec.probe(a.video,windows,meta,ff))
                studio.require(file_digest(a.video)==h,'Source changed');r={'status':'V450_PHASE_PROBE_NO_PROMOTION','source_sha256':h,'groups':groups,'automatic_promotion':False};write_report(a.output,r)
            elif a.mode=='owl-frames':r=models.frame_pack(ROOT,a.video,a.job,a.output,a.samples)
            elif a.mode=='encoding-study':
                _,pp,rr,_=studio.audit_plan(ROOT,a.video,a.job);r=hw.study(a.video.resolve(),studio.prev.job_path(ROOT,'v450_encoding_studies',a.job),rr['plans']['reference']['segments'],rr['duration'],pp['ratio'],ff,fp)
            else:
                studio.require(a.output and not a.output.exists(),'New output required');_,pp,rr,frames=studio.audit_plan(ROOT,a.video,a.job);studio.require(pp['base_job'],'Sequence probe currently requires historical base');_,base,nouns,verbs,records,frames=studio.load_base(ROOT,a.video,pp['base_job']);_,rows=sem.analyze(base,nouns,verbs,pp['ratio'],records,frames);sets={'temporal_only':[],'legacy_objects':frames}
                if a.objects:
                    studio.require(a.expected_sha==file_digest(a.objects),'Explicit OWL result SHA-256 required');x=read_json(a.objects);studio.require(x['source_sha256']==h and x['plan_sha256']==canonical_sha(pp) and x['model_identity']=={'model_id':models.MODEL,'revision':models.REV,'weight_sha256':models.WEIGHT_SHA},'OWL lineage mismatch');sets['owl_objects']=x['frames']
                result={}
                for name,obs in sets.items():
                    z,changes=rec.sequence(rows,records,nouns,obs);events=studio.prev.dense.events(z,'candidate');result[name]={'changes':len(changes),'events':events,'event_count':len(events)}
                studio.require(file_digest(a.video)==h,'Source changed');r={'status':'V450_SEQUENCE_DIAGNOSTIC_NO_PROMOTION','source_sha256':h,'plan_sha256':canonical_sha(pp),'object_report_sha256':file_digest(a.objects) if a.objects else None,'variants':result,'automatic_promotion':False};write_report(a.output,r)
        print(json.dumps(r,indent=2,allow_nan=False));return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError,subprocess.SubprocessError,AttributeError) as e:print('V450_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
