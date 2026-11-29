"""ActionLens v0.14 fixed sequence candidate and performance diagnostic CLI.

Model-only mode has no annotation accesses. Posthoc mode is for a previously
inspected EPIC validation video and NEVER selects candidate configurations.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions
from actionlens.epic_tsm_v080 import sha256_file, write_json_atomic
from actionlens.performance_advanced_v140 import (
    frozen_sequence_candidate,model_profile,supervised_profile,dashboard)
from actionlens.epic_selection_v090 import validate_full_windows


def source(root:Path,video_id:str)->tuple[dict,str]:
    if not video_id or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_' for c in video_id):
        raise ValueError('Unsafe video identifier')
    fp=root/f'outputs/v080_epic_tsm/{video_id}_tsm_windows.json'
    report=json.loads(fp.read_text(encoding='utf8'))
    windows,_,full=validate_full_windows(report)
    if not full or windows[0]['video_id']!=video_id:
        raise ValueError('Complete correct-video EPIC inference required')
    checkpoint=root/'weights/epic100/tsm_rgb.ckpt'
    if not checkpoint.is_file() or sha256_file(checkpoint)!=report['model']['checkpoint_sha256']:
        raise ValueError('Actual checkpoint missing or changed')
    return report,hashlib.sha256(fp.read_bytes()).hexdigest()


def compute(root:Path,video_id:str,*,posthoc:bool=False)->tuple[dict,dict,dict|None,str]:
    report,digest=source(root,video_id)
    candidate=frozen_sequence_candidate(report)
    candidate['source_model_report_sha256']=digest
    summary=model_profile(report,candidate)
    summary['source_model_report_sha256']=digest
    annotated=None
    if posthoc:
        gt=read_actions(root/'datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv',video_id)
        annotated=supervised_profile(report,candidate,gt)
        annotated['source_model_report_sha256']=digest
        annotated['source_annotation_sha256']=sha256_file(root/'datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv')
        annotated['source_model_only_candidate_sha256']=hashlib.sha256((json.dumps(candidate,sort_keys=True,ensure_ascii=False)+'\n').encode('utf8')).hexdigest()
    return candidate,summary,annotated,dashboard(summary,annotated)


def compute_expected_paths(root:Path,video_id:str)->dict[str,Path]:
    out=root/'reports/v140'
    return {'candidate':out/f'{video_id}_frozen_sequence_candidate.json',
            'model':out/f'{video_id}_advanced_model_statistics.json',
            'supervised':out/f'{video_id}_exploratory_recognition_and_detection.json',
            'dashboard':out/f'{video_id}_ml_performance_dashboard.html'}


def run(root:Path,video_id:str,mode:str)->dict:
    paths=compute_expected_paths(root,video_id)
    if mode=='audit':
        if not paths['candidate'].is_file() or not paths['model'].is_file():
            raise ValueError('Run model-only statistics before evidence audit')
        posthoc=paths['supervised'].is_file()
        candidate,summary,annotated,page=compute(root,video_id,posthoc=posthoc)
        expected={'candidate':candidate,'model':summary,'supervised':annotated}
        for name in ('candidate','model','supervised'):
            if expected[name] is None:continue
            if not paths[name].is_file() or json.loads(paths[name].read_text(encoding='utf8'))!=expected[name]:
                raise ValueError('Non-reproducible or modified '+name+' report')
        if paths['dashboard'].read_text(encoding='utf8')!=page:
            raise ValueError('Dashboard does not reproduce')
        return {'status':'V140_EVIDENCE_AND_CANDIDATE_REPRODUCIBLE','posthoc':posthoc,'dir':str(paths['model'].parent)}
    if mode=='model-only' and paths['supervised'].is_file():
        raise ValueError('Already post-hoc scored: preserve report and run audit; no model-only overwrite')
    if mode=='posthoc' and not paths['candidate'].is_file():
        raise ValueError('Run model-only candidate and lock it before accessing annotations')
    candidate,summary,annotated,page=compute(root,video_id,posthoc=mode=='posthoc')
    paths['model'].parent.mkdir(parents=True,exist_ok=True)
    if mode=='posthoc':
        saved=json.loads(paths['candidate'].read_text(encoding='utf8'))
        if candidate!=saved:
            raise ValueError('Frozen model-only candidate changed since initial generation')
    else:
        write_json_atomic(paths['candidate'],candidate)
        write_json_atomic(paths['model'],summary)
    if annotated is not None:
        write_json_atomic(paths['supervised'],annotated)
    paths['dashboard'].write_text(page,encoding='utf8')
    return {'status':'V140_EXPLORATORY_POSTHOC_COMPLETE_NOT_HELDOUT' if annotated else 'V140_MODEL_ONLY_FROZEN_CANDIDATE',
            'source_windows':summary['source_windows'],'candidate_intervals':candidate['candidate_event_count'],
            'changed_top1_windows':candidate['changed_top1_windows'],'dir':str(paths['model'].parent)}


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['model-only','posthoc','audit'],default='model-only')
    ap.add_argument('--video-id',default='P01_11')
    args=ap.parse_args()
    try:
        info=run(ROOT,args.video_id,args.mode)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,ZeroDivisionError,ImportError) as e:
        print('V140_ADVANCED_STATISTICS: BLOCKED',str(e),file=sys.stderr)
        return 2
    print('V140_ADVANCED_STATISTICS:',info['status'])
    print('OUTPUT_DIR:',info['dir'])
    for k in ('source_windows','candidate_intervals','changed_top1_windows'):
        if k in info:print(k.upper()+':',info[k])
    return 0

if __name__=='__main__':raise SystemExit(main())
