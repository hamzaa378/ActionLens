import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens.second_cache_v290 import run,INCOMPLETE

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','run','audit'),required=True);a=p.parse_args()
    try:
        r=run(ROOT,a.mode);print('V290_CACHE:',r['status']);print(json.dumps(r,indent=2));return 2 if r['status']==INCOMPLETE else 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:print('V290_CACHE_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
