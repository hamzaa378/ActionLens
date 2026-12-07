import os
# Bound CPU threads before NumPy import; no GPU or media decoding.
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens import advanced_v490 as v

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:print(json.dumps(v.run(ROOT,a.output),indent=2,allow_nan=False));return 0
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:print('V490_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
