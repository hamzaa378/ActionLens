import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens import interaction_v500b as v
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:print(json.dumps(v.run(ROOT,a.output),indent=2,allow_nan=False))
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:print('V500B_BLOCKED:',e,file=sys.stderr);sys.exit(2)
