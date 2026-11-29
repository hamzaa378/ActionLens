from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.batch_acquisition_v250 import freeze,run,run_lock

def main():
    p=argparse.ArgumentParser(description='Acquire a frozen batch of 3–5 EPIC videos without interactive prompts.')
    p.add_argument('--mode',choices=('plan','acquire','audit'),required=True)
    p.add_argument('--count',type=int,choices=(3,4,5),default=5)
    a=p.parse_args()
    try:
        if a.mode=='plan':
            with run_lock(ROOT):r=freeze(ROOT,a.count)
        else:r=run(ROOT,a.count,download=a.mode=='acquire')
        print('V250_BATCH:',r['status']);print(json.dumps(r,indent=2))
        return 2 if r['status']=='BATCH_INCOMPLETE' else 0
    except (ValueError,RuntimeError,TypeError,KeyError,OSError) as e:
        print('V250_BATCH_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
