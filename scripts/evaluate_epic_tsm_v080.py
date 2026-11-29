"""Post-hoc, held-out EPIC diagnostic. Never invoked during inference/selection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_actions import read_actions,read_class_map,validate_action_classes,annotation_coverage
from actionlens.action_eval import detection_metrics
from actionlens.epic_bridge import load_epic_model_predictions
from actionlens.epic_tsm_v080 import sha256_file,write_json_atomic
from actionlens.video_probe import probe_video
import shutil

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--video-id',default='P01_11')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'weights/epic100/tsm_rgb.ckpt')
    p.add_argument('--prediction-dir',type=Path,default=ROOT/'outputs/v080_epic_tsm')
    a=p.parse_args()
    try:
        video=ROOT/f'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/{a.video_id[:3]}/videos/{a.video_id}.MP4'
        if not shutil.which('ffprobe'):raise ValueError('FFprobe required')
        duration=probe_video(video,shutil.which('ffprobe'))['duration_seconds']
        raw=a.prediction_dir/f'{a.video_id}_tsm_windows.json'
        if not raw.is_file():raise ValueError('No real TSM inference results. Do not evaluate generic R3D labels as EPIC predictions.')
        model=json.loads(raw.read_text(encoding='utf8'))
        if model.get('status')!='MODEL_INFERENCE_COMPLETED_EPIC_LABELS':
            raise ValueError('Model results were not verified as actual inference')
        meta=model['model'];checksum=sha256_file(a.checkpoint)
        if meta['checkpoint_sha256']!=checksum:raise ValueError('Checkpoint fingerprint changed')
        if not meta['full_video_processed']:raise ValueError('Partial clip inference; process full video before coverage evaluation')
        predicted,provenance=load_epic_model_predictions(
            a.prediction_dir/f'{a.video_id}_tsm_detections.jsonl',
            video_id=a.video_id,duration=duration,checkpoint_sha256=checksum,model_name=meta['model_name'])
        folder=ROOT/'datasets/epic_kitchens/annotations_source'
        gt=read_actions(folder/'EPIC_100_validation.csv',a.video_id)
        verbs=read_class_map(folder/'EPIC_100_verb_classes.csv')
        nouns=read_class_map(folder/'EPIC_100_noun_classes.csv')
        validate_action_classes(gt,verbs,nouns)
        mAP=detection_metrics(gt,predicted)
        highlight_file=a.prediction_dir/f'{a.video_id}_tsm_highlights.json'
        if not highlight_file.is_file():raise ValueError('Missing 15% highlight selections')
        highlights=json.loads(highlight_file.read_text(encoding='utf8'))
        coverage=annotation_coverage(gt,highlights['highlights'],duration)
        result={'release':'0.8.0','status':'POSTHOC_HELD_OUT_EPIC_DIAGNOSTIC',
                'video_id':a.video_id,'model':meta,'prediction_provenance':provenance,
                'detection_metrics':mAP,'highlight_coverage':{k:v for k,v in coverage.items() if k!='action_details'},
                'warning':'One-video EPIC validation diagnostic; not organizer action mAP or FPVSum highlight F1. Do not tune thresholds on this validation video.'}
        out=ROOT/f'reports/v080/{a.video_id}_tsm_posthoc_evaluation.json'
        write_json_atomic(out,result)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print('V080_TSM_EVALUATION: BLOCKED',str(exc),file=sys.stderr);return 2
    print('V080_TSM_EVALUATION: PASS post-hoc GT diagnostic only')
    print('INTERNAL_TEMPORAL_MAP:',mAP['mean_map'])
    print('PAIR_COVERAGE:',coverage['distinct_pair_coverage'])
    print('REPORT:',out)
    return 0
if __name__=='__main__':raise SystemExit(main())
