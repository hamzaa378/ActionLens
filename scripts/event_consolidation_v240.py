from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens.event_consolidation_v240 import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','run','audit'),required=True);a=p.parse_args()
    try:
        if a.mode=='plan':
            write_once(ROOT/PLAN,make_plan(ROOT));print('V240_EVENTS: PLAN_FROZEN')
        else:
            r=run(ROOT,read_json(ROOT/PLAN))
            if a.mode=='run':write_once(ROOT/RESULT,r)
            elif read_json(ROOT/RESULT)!=r:raise ImprovementError('Event benchmark not reproducible')
            print('V240_EVENTS:', 'BENCHMARK_REPRODUCIBLE_NO_PROMOTION' if a.mode=='audit' else r['status']);print(json.dumps(r['aggregate'],indent=2))
        return 0
    except (ValueError,RuntimeError,TypeError,KeyError,FileNotFoundError,OSError,ImportError) as e:print('V240_EVENTS_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
