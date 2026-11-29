from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.class_batch_v310 import run

def main():
    p=argparse.ArgumentParser(description='Unattended class-aware training batch, 3–5 new participants.')
    p.add_argument('--mode',choices=('plan','acquire','audit','browser','import'),required=True)
    p.add_argument('--count',choices=(3,4,5),type=int,default=5)
    p.add_argument('--workers',choices=(1,2,3),type=int,default=1)
    p.add_argument('--browser-folder',type=Path,default=Path.home()/'Downloads')
    a=p.parse_args()
    try:
        result=run(ROOT,a.mode,a.count,a.workers,a.browser_folder.resolve())
        print('V310_BATCH:',result['status']);print(json.dumps(result,indent=2))
        return 2 if result['status']=='CLASS_BATCH_INCOMPLETE' else 0
    except (ValueError,RuntimeError,TypeError,KeyError,OSError) as e:
        print('V310_BATCH_BLOCKED:',e,file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
