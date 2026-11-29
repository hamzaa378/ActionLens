"""Post-hoc exploration ONLY: compare independently selected highlights at held-out GT.

This script cannot modify model predictions or produce selection. Repeated
P01_11 inspection is exploratory and must not guide hyperparameter tuning.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions,annotation_coverage,read_class_map,validate_action_classes
from actionlens.action_eval import detection_metrics
from actionlens.epic_bridge import load_epic_model_predictions
from actionlens.epic_tsm_v080 import sha256_file,write_json_atomic
from actionlens.epic_selection_v090 import validate_full_windows


def evaluate(root:Path, video_id:str='P01_11')->dict:
    folder=root/'datasets/epic_kitchens/annotations_source'
    a=read_actions(folder/'EPIC_100_validation.csv',video_id)
    verbs=read_class_map(folder/'EPIC_100_verb_classes.csv')
    nouns=read_class_map(folder/'EPIC_100_noun_classes.csv')
    validate_action_classes(a,verbs,nouns)
    raw_path=root/f'outputs/v080_epic_tsm/{video_id}_tsm_windows.json'
    report=json.loads(raw_path.read_text(encoding='utf8'))
    rows,duration,full=validate_full_windows(report)
    if not full or rows[0]['video_id']!=video_id:raise ValueError('Need exact full video model predictions')
    digest=sha256_file(root/'weights/epic100/tsm_rgb.ckpt')
    if digest!=report['model']['checkpoint_sha256']:
        raise ValueError('Model checkpoint changed')
    predictions,provenance=load_epic_model_predictions(
        raw_path.with_name(video_id+'_tsm_detections.jsonl'),video_id=video_id,duration=duration,
        checkpoint_sha256=digest,model_name=report['model']['model_name'])
    if report.get('event_predictions')!=predictions:
        raise ValueError('Independent detections have changed')
    metrics=detection_metrics(a,predictions)
    items=[('v030_motion_novelty',root/f'outputs/v030_baseline/{video_id}_baseline.json'),
           ('v070_diverse_generic',root/f'outputs/v070_diverse_preview/{video_id}_diverse_preview.json'),
           ('v090_epic_model',root/f'outputs/v090_epic_highlights/{video_id}_epic_highlights.json')]
    comparison=[]
    for label,path in items:
        obj=json.loads(path.read_text(encoding='utf8'))
        if obj.get('video_id')!=video_id:raise ValueError('Compared summaries belong to different videos')
        coverage=annotation_coverage(a,obj['highlights'],duration)
        comparison.append({'system':label,'source':str(path),
            **{k:v for k,v in coverage.items() if k!='action_details'}})
    output={'release':'0.9.0','status':'EXPLORATORY_POSTHOC_ONE_VIDEO_ONLY',
            'video_id':video_id,'model_checkpoint_sha256':digest,
            'model_prediction_provenance':provenance,
            'internal_temporal_detection':metrics,'comparison':comparison,
            'caution':'P01_11 validation has been inspected repeatedly in development. '
                      'Do not tune on its results; use independent held-out videos for generalization. '
                      'No FPVSum frame-level F1 or organizer challenge mAP is claimed.'}
    return output


def main()->int:
    p=argparse.ArgumentParser();p.add_argument('--video-id',default='P01_11')
    a=p.parse_args()
    try:
        result=evaluate(ROOT,a.video_id)
        target=ROOT/f'reports/v090/{a.video_id}_posthoc_comparison.json'
        write_json_atomic(target,result)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        print('V090_EPIC_COMPARE: BLOCKED',str(exc),file=sys.stderr)
        return 2
    print('V090_EPIC_COMPARE: PASS (EXPLORATORY POST-HOC ONLY)')
    for item in result['comparison']:
        print(item['system'],'seconds=',item['selected_seconds'],
              'gt_instance=',item['gt_action_instance_coverage'],
              'distinct_pairs=',item['distinct_pair_coverage'])
    print('INTERNAL_TEMPORAL_MAP:',result['internal_temporal_detection']['mean_map'])
    print('REPORT:',target)
    return 0
if __name__=='__main__':raise SystemExit(main())
