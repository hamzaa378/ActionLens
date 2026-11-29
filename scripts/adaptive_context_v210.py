from pathlib import Path
import argparse,sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens.adaptive_context_v210 import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','run','audit'),required=True);p.add_argument('--participant',choices=FOLDS);p.add_argument('--authorize',choices=('ADAPT',));a=p.parse_args()
    try:
        if a.mode=='plan':
            plan=make_plan(ROOT);write_once(ROOT/PLAN,plan);print('V210_CONTEXT: PLAN_FROZEN');print(json.dumps(plan,indent=2))
        elif a.mode=='run':
            if a.authorize!='ADAPT' or not a.participant:raise ImprovementError('Explicit ADAPT and participant required')
            result=run_native(ROOT,read_json(ROOT/PLAN),a.participant);print('V210_CONTEXT: HISTORICAL_REPLAY_AND_ADAPTIVE_COMPLETE_NO_PROMOTION');print(json.dumps({k:{x:m[x] for x in ('delta_pair','delta_map','corrected','introduced')} for k,m in result['metrics'].items()},indent=2))
        else:
            result=audit(ROOT,read_json(ROOT/PLAN));done='_'.join(x['participant_id'] for x in result['complete']) or 'none';write_once(ROOT/'reports/v210'/f'adaptive_audit_{done}.json',result);print('V210_CONTEXT:',result['status']);print(json.dumps({'missing':result['missing'],'aggregate':result['aggregate']},indent=2))
        return 0
    except (ValueError,RuntimeError,TypeError,KeyError,FileNotFoundError,OSError,ImportError) as e:
        print('V210_CONTEXT_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
