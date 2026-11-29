from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens.fusion_benchmark_v220 import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','run','audit'),required=True);a=p.parse_args()
    try:
        if a.mode=='plan':
            plan=make_plan(ROOT);write_once(ROOT/PLAN,plan);print('V220_CPU: PLAN_FROZEN')
        else:
            result=run(ROOT,read_json(ROOT/PLAN))
            if a.mode=='run':write_once(ROOT/RESULT,result)
            elif result!=read_json(ROOT/RESULT):raise ImprovementError('Benchmark receipt changed')
            print('V220_CPU:',result['status'] if a.mode=='run' else 'BENCHMARK_REPRODUCIBLE_NO_PROMOTION')
            print(json.dumps({'aggregate':result['aggregate'],'retrospective_lopo':{'aggregate':result['retrospective_lopo']['aggregate'],'selected_policies':{r['heldout_train_participant']:r['selected_policy'] for r in result['retrospective_lopo']['folds']}}},indent=2))
        return 0
    except (ValueError,RuntimeError,TypeError,KeyError,FileNotFoundError,OSError,ImportError) as e:
        print('V220_CPU_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
