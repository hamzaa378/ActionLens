from pathlib import Path
import argparse,sys,json
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens.dense_localization_v230 import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','run','audit'),required=True);p.add_argument('--participant',choices=FOLDS);p.add_argument('--stride',type=float,choices=STRIDES);p.add_argument('--authorize',choices=('DENSE',));a=p.parse_args()
    try:
        if a.mode=='plan':
            plan=make_plan(ROOT);write_once(ROOT/PLAN,plan);print('V230_DENSE: PLAN_FROZEN')
        elif a.mode=='run':
            if a.authorize!='DENSE' or a.participant is None or a.stride is None:raise ImprovementError('Explicit DENSE, participant and stride required')
            result=run_native(ROOT,read_json(ROOT/PLAN),a.participant,a.stride);print('V230_DENSE: ONE_VIDEO_COMPLETE_NO_PROMOTION');print(json.dumps({k:{n:m[n] for n in ('delta_map_same_policy','delta_map_vs_original')} for k,m in result['metrics'].items()},indent=2))
        else:
            result=audit(ROOT,read_json(ROOT/PLAN));name='dense_audit_'+('_'.join(result['complete']) or 'none')+'.json';write_once(ROOT/'reports/v230'/name,result);print('V230_DENSE:',result['status']);print(json.dumps(result,indent=2))
        return 0
    except (ValueError,RuntimeError,TypeError,KeyError,FileNotFoundError,OSError,ImportError) as e:print('V230_DENSE_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
