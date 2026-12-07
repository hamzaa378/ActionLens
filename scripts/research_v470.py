import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens import research_v470 as v
from actionlens.training_cohort_v160 import file_digest

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['freeze','score','raw-pilot']);p.add_argument('--video',type=Path);p.add_argument('--job');p.add_argument('--owl-job');p.add_argument('--objects',type=Path);p.add_argument('--spec',type=Path);p.add_argument('--expected-sha',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--bundle',type=Path);p.add_argument('--samples',type=int,default=12);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args()
    try:
        if a.mode=='freeze':
            v.require(a.video and a.job and a.owl_job and a.objects,'Video, job, owl-job and objects required');r=v.frozen(ROOT,a.video.resolve(),a.job,a.objects,a.owl_job,a.expected_sha,a.output)
        elif a.mode=='raw-pilot':
            from actionlens import raw_objects_v470 as raw
            v.require(a.video and a.objects and a.bundle,'Video, objects and bundle required');r=raw.run(ROOT,a.video.resolve(),a.objects,a.expected_sha,a.bundle,a.output,a.device,a.samples)
        else:
            v.require(a.spec,'Frozen spec required');r=v.score(ROOT,a.spec,a.expected_sha,a.output)
        print(json.dumps(r,indent=2,allow_nan=False));return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:print('V470_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
