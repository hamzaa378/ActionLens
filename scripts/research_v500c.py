import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens import summary_v500c as v, review_v500c as r
from actionlens.training_cohort_v160 import read_json
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True);a=sub.add_parser('run');a.add_argument('--output',type=Path,required=True);a.add_argument('--frozen',type=Path);a=sub.add_parser('review');a.add_argument('--plan',type=Path,required=True);a.add_argument('--video',choices=v.DURATIONS,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--seed',type=int,default=500);a.add_argument('--reviewer',default='reviewer01');a=sub.add_parser('collect');a.add_argument('--folder',type=Path,required=True);a.add_argument('--ratings',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:
        if a.command=='run':result=v.run(ROOT,a.output,a.frozen)
        elif a.command=='review':result=r.pack(read_json(a.plan),a.video,a.output,a.seed,a.reviewer)
        else:result=r.collect(a.folder,a.ratings,a.output)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:print('V500C_BLOCKED:',e,file=sys.stderr);sys.exit(2)
