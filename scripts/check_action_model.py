"""No-download check of optional ML dependencies and local model artifacts."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.model_readiness import inspect_runtime


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'reports/v040/action_model_readiness.json')
    a=p.parse_args()
    report=inspect_runtime(a.checkpoint)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('ACTION_MODEL_PREFLIGHT: INSPECTED_ONLY (NO PRETRAINED INFERENCE)')
    print('DEPENDENCIES:',report['dependencies'])
    print('CHECKPOINT_PRESENT:',report['checkpoint_present'])
    print('REPORT:',a.out)
    return 0
if __name__=='__main__':sys.exit(main())
