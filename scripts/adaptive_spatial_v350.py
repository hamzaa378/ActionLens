import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for p in ('src','scripts'):sys.path.insert(0,str(ROOT/p))
from actionlens.adaptive_spatial_v350 import run,BASE
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=('run','audit'));a=p.parse_args()
    try:
        r=run(ROOT,a.mode);print('V350_STAGE_B:',r['status'])
        for name,m in r['policies'].items(): print(name, f'{m["correct"]}/{m["eligible"]}',f'{m["net_correct"]:+d}', 'estimated forwards',m['estimated_forwards'])
        print('LOPO:',r['lopo']['correct'],'/',r['lopo']['eligible'],'net',r['lopo']['net_correct']);print(r['recommendation']);print('REPORT:',ROOT/'reports/v350/stageB')
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:
        print('V350_STAGE_B_BLOCKED:',e,file=sys.stderr);raise SystemExit(2)
