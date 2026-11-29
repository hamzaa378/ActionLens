import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens.proxy_pilot_v330 import run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','run'),required=True);a=p.parse_args()
    try:
        r=run(ROOT,a.mode);print('V330_PROXY:',r['status']);print(json.dumps(r,indent=2))
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:
        print('V330_PROXY_BLOCKED:',e,file=sys.stderr);raise SystemExit(2)
