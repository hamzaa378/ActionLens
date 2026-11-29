"""Opt-in official model download; no data/weights in versioned source ZIP."""
from __future__ import annotations
import argparse,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.pretrained_video import checkpoint_status,_load_model,ModelReadinessError

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--allow-download',action='store_true')
    args=p.parse_args()
    try:
        _,_,_,_,device,status=_load_model(ROOT,args.allow_download,'cpu')
    except (OSError,ValueError,ModelReadinessError) as exc:
        print('R3D18_CHECKPOINT: BLOCKED '+str(exc),file=sys.stderr)
        return 2
    path=ROOT/'reports/v050/r3d18_checkpoint_status.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(status,indent=2)+'\n',encoding='utf8')
    print('R3D18_CHECKPOINT: PASS official pretrained model loaded; SHA256 verified')
    print('CHECKPOINT:',status['checkpoint'])
    print('MODEL_LABELS: Kinetics-400 (NOT EPIC)')
    print('REPORT:',path)
    return 0
if __name__=='__main__':raise SystemExit(main())
