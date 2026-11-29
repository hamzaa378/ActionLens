import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens.second_evaluation_v300 import run

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','run','audit'),required=True);a=p.parse_args()
    try:
        r=run(ROOT,a.mode);print('V300_EVAL:', 'BENCHMARK_REPRODUCIBLE_NO_PROMOTION' if a.mode=='audit' else r['status']);print(json.dumps(r.get('aggregate',r),indent=2));return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:print('V300_EVAL_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
