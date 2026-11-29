"""v0.8.2: Strict architecture and tensor mapping gate for separately acquired EPIC TSM.

Uses weights_only=True exclusively. Imports the user's separately cloned official
research code ONLY after explicit opt-in. Never downloads or runs on video.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_tsm_v080 import (safe_checkpoint,sha256_file,summarize_state,
                                     load_official_tsm,write_json_atomic,
                                     TSMCompatibilityError,CLASSES)
from run_epic_tsm_v080 import model_origin


def verify(checkpoint:Path,repo:Path,*,device='cpu', report:Path|None=None):
    """A successful result means an exact strict model load, NOT video inference."""
    if report is None:
        report=ROOT/'reports/v082/tsm_strict_compatibility.json'
    status={'release':'0.8.2','status':'NOT_RUN','checkpoint':str(checkpoint),
            'source_repo':str(repo), 'device':device,
            'checkpoint_loading':'weights_only=True',
            'weights_modified':False,'used_ground_truth':False,
            'real_video_inference':False,
            'warning':'Model code is imported from a separately cloned research repository. Pin its commit and review it before opting in. Local checkpoint SHA is not an official signature.'}
    t0=time.monotonic()
    try:
        if device not in ('cpu','cuda'):
            raise TSMCompatibilityError('Choose cpu or cuda for compatibility gate')
        source=model_origin(repo)
        status['official_source_commit']=source['commit']
        status['checkpoint_sha256']=sha256_file(checkpoint)
        state=safe_checkpoint(checkpoint)
        summary=summarize_state(state)
        status['tensor_count']=summary['tensor_count']
        status['scalar_tensor_count']=summary['scalar_tensor_count']
        status['candidate_classifier_heads']=summary['candidate_classifier_heads']
        expected=[h for h in summary['candidate_classifier_heads'] if h['shape']==[CLASSES,2048]]
        if not expected:
            raise TSMCompatibilityError('397 x 2048 classifier weights are absent; wrong checkpoint or architecture')
        model,prefix=load_official_tsm(repo,state,device=device)
        if not hasattr(model,'new_fc') or model.new_fc is None or tuple(model.new_fc.weight.shape)!=(CLASSES,2048):
            raise TSMCompatibilityError('Unexpected classifier shape after strict loading')
        status.update(status='STRICT_MODEL_STATE_MATCHED',prefix_removed=prefix,
                      model_head=list(model.new_fc.weight.shape),
                      model_state_key_count=len(model.state_dict()),
                      real_video_inference=False,
                      next_step='Run RUN_36_EPIC_TSM_8_WINDOWS_FRESH_WINDOWS_CMD.cmd for actual predictions.')
    except (TSMCompatibilityError,ValueError,OSError,ImportError,RuntimeError,FileNotFoundError) as exc:
        status.update(status='STRICT_MODEL_COMPATIBILITY_BLOCKED',
                      blocker_type=type(exc).__name__,blocker=str(exc)[:5000],
                      next_step='Upload reports/v082/tsm_strict_compatibility.json; do not use strict=False or weights_only=False.')
    finally:
        status['elapsed_seconds']=round(time.monotonic()-t0,3)
        write_json_atomic(report,status)
    return status


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,default=ROOT/'weights/epic100/tsm_rgb.ckpt')
    p.add_argument('--repo',type=Path,default=ROOT/'tools/epic100_official_action_models')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--report',type=Path,default=ROOT/'reports/v082/tsm_strict_compatibility.json')
    a=p.parse_args()
    outcome=verify(a.checkpoint,a.repo,device=a.device,report=a.report)
    print('V082_TSM_STRICT_GATE:',outcome['status'],flush=True)
    print('REPORT:',a.report,flush=True)
    if outcome['status']!='STRICT_MODEL_STATE_MATCHED':
        print('BLOCKER:',outcome.get('blocker','unknown'),flush=True)
        return 2
    print('STATE_KEYS:',outcome['model_state_key_count'],'PREFIX_REMOVED:',outcome['prefix_removed'],flush=True)
    print('NOTE: No real video inference was performed.',flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
