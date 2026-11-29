"""Passive official-model asset gate, no PyTorch or unpickling required."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_tsm_security_v070 import write_gate_report,inspect_checkpoint_archive

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--report',type=Path,default=ROOT/'reports/v070/official_tsm_asset_gate.json')
    p.add_argument('--inspect-file',type=Path,help='Validate an opt-in download before promoting it to protected weights')
    a=p.parse_args()
    if a.inspect_file:
        result=inspect_checkpoint_archive(a.inspect_file)
        print('V070_CHECKPOINT_PREPROMOTION:',result['status'])
        print('LOCAL_SHA256:',result.get('local_sha256'))
        return 0 if result['status']=='ARCHIVE_PLAUSIBLE_NOT_AUTHENTICATED' else 2
    info=write_gate_report(ROOT,a.report)
    print('V070_EPIC_TSM_ASSETS:',info['status'])
    print('SOURCE_PRESENT:',info['official_repo_present'])
    print('CHECKPOINT_STATUS:',info['checkpoint']['status'])
    print('EPIC_GPU_INFERENCE: NOT VERIFIED')
    print('REPORT:',a.report)
    return 0
if __name__=='__main__':raise SystemExit(main())
