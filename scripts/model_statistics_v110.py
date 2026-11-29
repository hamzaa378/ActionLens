"""ActionLens v0.11.0: model-only statistics + optional post-hoc GT evaluation.

Neither path modifies the original model predictions, video, v0.9 selection,
or the v0.10 object labels. Evaluation never feeds predictions/selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_tsm_v080 import sha256_file,write_json_atomic
from actionlens.epic_actions import read_actions,read_class_map,validate_action_classes
from actionlens.epic_selection_v090 import validate_full_windows
from actionlens.action_review_v100 import build_review
from actionlens.performance_v110 import profile,evaluate,stats_csv,dashboard


def _source_files(root:Path,video_id:str)->tuple[Path,Path]:
    if not video_id or '/' in video_id or '\\' in video_id or not all(c.isalnum() or c=='_' for c in video_id):
        raise ValueError('Unsafe or invalid video ID')
    return root/f'outputs/v080_epic_tsm/{video_id}_tsm_windows.json',root/'weights/epic100/tsm_rgb.ckpt'


def _read_verified(root:Path,video_id:str)->tuple[dict,str]:
    path,checkpoint=_source_files(root,video_id)
    report=json.loads(path.read_text(encoding='utf8'))
    rows,duration,full=validate_full_windows(report)
    if not full or any(r['video_id']!=video_id for r in rows):
        raise ValueError('Complete correct-video EPIC TSM inference required')
    if sha256_file(checkpoint)!=report['model']['checkpoint_sha256']:
        raise ValueError('Source checkpoint has changed; refusing mixed provenance')
    return report,hashlib.sha256(path.read_bytes()).hexdigest()


def _add_vocabulary_names(root:Path, model:dict)->None:
    # Official class lookup tables are a public vocabulary, not action annotations.
    folder=root/'datasets/epic_kitchens/annotations_source'
    v=folder/'EPIC_100_verb_classes.csv';n=folder/'EPIC_100_noun_classes.csv'
    if not v.is_file() or not n.is_file():
        model['vocabulary_status']='CLASS_LOOKUP_NOT_PRESENT';return
    verbs=read_class_map(v);nouns=read_class_map(n)
    if set(verbs)!=set(range(97)) or set(nouns)!=set(range(300)):
        raise ValueError('Incomplete official EPIC-100 class lookup')
    for x in model['top_pairs']:
        x['verb']=verbs[x['verb_class']]['key'];x['noun']=nouns[x['noun_class']]['key']
    model['vocabulary_status']='OFFICIAL_CLASS_LOOKUP_ONLY_NO_ACTION_ANNOTATIONS'

def compute(root:Path, video_id:str='P01_11',*,annotated:bool=False)->dict:
    report,source_sha=_read_verified(root,video_id)
    out=root/'reports/v110';out.mkdir(parents=True,exist_ok=True)
    model=profile(report)
    _add_vocabulary_names(root,model)
    model['source_model_report_sha256']=source_sha
    model_path=out/f'{video_id}_model_statistics.json'
    write_json_atomic(model_path,model)
    csv_path=out/f'{video_id}_model_statistics.csv'
    csv_path.write_text(stats_csv(model),encoding='utf8',newline='')
    gt_metrics=None
    if annotated:
        folder=root/'datasets/epic_kitchens/annotations_source'
        gt=read_actions(folder/'EPIC_100_validation.csv',video_id)
        verbs=read_class_map(folder/'EPIC_100_verb_classes.csv')
        nouns=read_class_map(folder/'EPIC_100_noun_classes.csv')
        validate_action_classes(gt,verbs,nouns)
        comparisons={}
        for name,relative in (
            ('v030_motion',f'outputs/v030_baseline/{video_id}_baseline.json'),
            ('v070_generic',f'outputs/v070_diverse_preview/{video_id}_diverse_preview.json'),
            ('v090_epic',f'outputs/v090_epic_highlights/{video_id}_epic_highlights.json')):
            fp=root/relative
            if not fp.is_file():
                raise ValueError(f'Missing comparison artifact: {fp}')
            selection=json.loads(fp.read_text(encoding='utf8'))
            if selection.get('video_id')!=video_id:
                raise ValueError('Comparison video ID mismatch')
            comparisons[name]=selection['highlights']
        review=build_review(report,verbs,nouns)
        smoothed=[{'video_id':video_id,'verb_class':e['verb_class'],'noun_class':e['noun_class'],
                   'start':e['start'],'end':e['end'],'confidence':e['mean_evidence']}
                   for e in review['proposed_events']]
        gt_metrics=evaluate(report,gt,comparators=comparisons,smoothed_events=smoothed)
        gt_metrics['source_model_report_sha256']=source_sha
        gt_metrics['evaluation_split']='EPIC_100_validation'
        gt_metrics['label_source']='OFFICIAL_ANNOTATIONS_ONLY_FOR_POSTHOC_MEASUREMENT'
        gt_metrics['warning']='P01_11 has been repeatedly inspected. Do not tune model thresholds, weights, or fusion based on its scores.'
        write_json_atomic(out/f'{video_id}_exploratory_evaluation.json',gt_metrics)
    dashboard_file=out/f'{video_id}_performance_dashboard.html'
    dashboard_file.write_text(dashboard(model,gt_metrics),encoding='utf8')
    return {'status':'MODEL_ONLY_PROFILE_AND_EXPLORATORY_EVALUATION' if annotated else 'MODEL_ONLY_PROFILE',
            'model_statistics':model, 'exploratory':gt_metrics,
            'dashboard':str(dashboard_file), 'model_path':str(model_path)}


def audit(root:Path,video_id:str='P01_11')->dict:
    """Recompute without mutation and reject outdated or forged performance files."""
    report,source_sha=_read_verified(root,video_id)
    out=root/'reports/v110'
    disk=json.loads((out/f'{video_id}_model_statistics.json').read_text(encoding='utf8'))
    expected=profile(report);_add_vocabulary_names(root,expected)
    expected['source_model_report_sha256']=source_sha
    if disk!=expected:
        raise ValueError('Model-only performance statistics do not reproduce')
    if (out/f'{video_id}_model_statistics.csv').read_text(encoding='utf8')!=stats_csv(expected):
        raise ValueError('Statistics CSV does not reproduce')
    gt_file=out/f'{video_id}_exploratory_evaluation.json'
    gt_report=None
    if gt_file.is_file():
        # No re-evaluation in audit to avoid inadvertent dependence on GT here.
        gt_report=json.loads(gt_file.read_text(encoding='utf8'))
        if gt_report.get('source_model_report_sha256')!=source_sha or gt_report.get('video_id')!=video_id or gt_report.get('status')!='EXPLORATORY_ONE_VIDEO_ANNOTATED_EVALUATION_NOT_OFFICIAL':
            raise ValueError('Exploratory evaluation provenance mismatch')
    if (out/f'{video_id}_performance_dashboard.html').read_text(encoding='utf8')!=dashboard(expected,gt_report):
        raise ValueError('Performance dashboard does not reproduce')
    return {'status':'V110_PERFORMANCE_STATISTICS_REPRODUCIBLE',
            'source_windows':expected['source_windows'],
            'independent_heldout_videos':0,
            'has_posthoc_groundtruth':gt_report is not None,
            'preserved_baseline':'v0.9.1 accepted original outputs unchanged'}


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--video-id',default='P01_11')
    ap.add_argument('--mode',choices=['profile','posthoc','audit'],default='profile')
    args=ap.parse_args()
    try:
        if args.mode=='audit':result=audit(ROOT,args.video_id)
        else:result=compute(ROOT,args.video_id,annotated=args.mode=='posthoc')
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,ImportError) as exc:
        print('V110_PERFORMANCE: BLOCKED',str(exc),file=sys.stderr);return 2
    print('V110_PERFORMANCE:',result['status'])
    if args.mode=='audit':
        print('WINDOWS:',result['source_windows'])
        return 0
    p=result['model_statistics'];timing=p['time_statistics'];scores=p['score_statistics']
    print('VIDEO:',p['video_id'],'WINDOWS:',p['source_windows'])
    print('MEAN_TOP1_SCORE_NOT_ACCURACY:',scores['mean_top1_score'])
    print('LOW_SCORE_WINDOWS_LT_0_30:',scores['low_score_below_030'])
    print('PROCESSING_VIDEO_SECONDS_PER_WALL_SECOND:',timing['video_seconds_per_wall_second'])
    if result['exploratory']:
        q=result['exploratory']['clip_midpoint_agreement']
        print('EXPLORATORY_CLIP_PAIR_AGREEMENT:',q['rates']['pair_correct'],'ELIGIBLE:',q['eligible_windows'])
        print('INTERNAL_TEMPORAL_MAP_NOT_OFFICIAL:',result['exploratory']['temporal_detection']['mean_map'])
        print('CAUTION: Inspected validation P01_11. No independent generalization claim.')
    print('DASHBOARD:',result['dashboard'])
    return 0

if __name__=='__main__':raise SystemExit(main())
