from pathlib import Path
import argparse,sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens.temporal_context_v200 import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','run','audit'),required=True);p.add_argument('--participant',choices=FOLDS);p.add_argument('--authorize',choices=('CONTEXT',));args=p.parse_args()
    try:
        if args.mode=='plan':
            plan=make_plan(ROOT);write_once(ROOT/PLAN,plan)
            print('V200_CONTEXT: FROZEN_NO_WEIGHT_UPDATE_PLAN');print(json.dumps({'prior_lopo':plan['prior_lopo_audit'],'expansion_proposal':plan['expansion_proposal']},indent=2))
        elif args.mode=='run':
            if args.authorize!='CONTEXT' or args.participant not in FOLDS:raise ImprovementError('Explicit CONTEXT authorization and participant required')
            result=run_native(ROOT,read_json(ROOT/PLAN),args.participant)
            print('V200_CONTEXT: REPLAY_PASSED_CONTEXT_COMPLETE_NO_PROMOTION');print(json.dumps({k:{x:v[x] for x in ('delta_pair','delta_map','corrected','introduced')} for k,v in result['metrics'].items()},indent=2))
        else:
            audit=audit_results(ROOT,read_json(ROOT/PLAN));print('V200_CONTEXT:',audit['status']);print(json.dumps(audit,indent=2))
            done='_'.join(x['participant_id'] for x in audit['complete']) or 'none';write_once(ROOT/'reports/v200'/f'context_audit_{done}.json',audit)
        return 0
    except (ValueError,RuntimeError,TypeError,KeyError,FileNotFoundError,OSError) as exc:
        print('V200_CONTEXT_BLOCKED:',exc,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
