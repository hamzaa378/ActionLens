"""v0.10 read-only reproducibility audit for EPIC action/object captions."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.action_review_v100 import build_review,bins_csv,review_html
from actionlens.object_labels_v100 import (build_object_index,objects_csv,
    build_highlight_captions,captions_srt,objects_html_section)
from actionlens.evidence_v091 import audit
from actionlens.epic_actions import read_class_map
from actionlens.video_probe import probe_video
import shutil


def verify(root:Path,video_id:str='P01_11')->dict:
    lineage=audit(root,video_id=video_id,require_complete=True,verify_movie=True)
    data=root/'outputs/v100_object_labels'
    model_path=root/f'outputs/v080_epic_tsm/{video_id}_tsm_windows.json'
    summary_path=root/f'outputs/v090_epic_highlights/{video_id}_epic_highlights.json'
    report=json.loads(model_path.read_text(encoding='utf8'))
    summary=json.loads(summary_path.read_text(encoding='utf8'))
    folder=root/'datasets/epic_kitchens/annotations_source'
    verbs=read_class_map(folder/'EPIC_100_verb_classes.csv')
    nouns=read_class_map(folder/'EPIC_100_noun_classes.csv')
    expected={
        'review_json':build_review(report,verbs,nouns),
        'object_json':build_object_index(report,nouns,summary['highlights']),
        'captions_json':build_highlight_captions(report,summary['highlights'],verbs,nouns),
    }
    sha_model=hashlib.sha256(model_path.read_bytes()).hexdigest()
    sha_summary=hashlib.sha256(summary_path.read_bytes()).hexdigest()
    for data_out in expected.values():
        data_out['model_report_sha256']=sha_model
        data_out['highlight_selection_sha256']=sha_summary
        data_out['checkpoint_sha256']=report['model']['checkpoint_sha256']
    paths={
        'review_json':data/f'{video_id}_action_review.json',
        'object_json':data/f'{video_id}_predicted_objects.json',
        'captions_json':data/f'{video_id}_highlight_captions.json',
        'review_csv':data/f'{video_id}_evidence_grid.csv',
        'object_csv':data/f'{video_id}_predicted_objects.csv',
        'captions_srt':data/f'{video_id}_labeled_preview.srt',
        'review_html':data/f'{video_id}_action_review.html',
    }
    for kind,expected_obj in expected.items():
        actual=json.loads(paths[kind].read_text(encoding='utf8'))
        if actual!=expected_obj:
            raise ValueError(f'{kind}: does not reproduce from full model data and official vocabularies')
    static={
        'review_csv':bins_csv(expected['review_json']),
        'object_csv':objects_csv(expected['object_json']),
        'captions_srt':captions_srt(expected['captions_json']),
        'review_html':review_html(expected['review_json']).replace(
            '</body>',objects_html_section(expected['object_json'])+'</body>'),
    }
    for kind,content in static.items():
        if paths[kind].read_text(encoding='utf8')!=content:
            raise ValueError(f'{kind}: content does not reproduce from model-only data')
    movie=data/f'{video_id}_labeled_preview.mp4'
    rendered=False;duration=None
    if movie.exists():
        tool=shutil.which('ffprobe')
        if not tool:raise ValueError('FFprobe missing; cannot inspect labeled movie')
        probe=probe_video(movie,tool)
        if probe.get('probe_status')!='PROBED_UNVERIFIED':
            raise ValueError('Labeled MP4 probe failed')
        duration=probe['duration_seconds']
        if duration>report['model']['video_duration']*.15+.002:
            raise ValueError('Labeled MP4 exceeds 15 percent limit')
        accepted=root/f'outputs/v090_epic_highlights/{video_id}_epic_highlights.mp4'
        accepted_probe=probe_video(accepted,tool)
        if abs(duration-accepted_probe['duration_seconds'])>.1:
            raise ValueError('Labeled video duration differs from accepted summary')
        if probe['has_audio']!=accepted_probe['has_audio']:
            raise ValueError('Labeled video audio presence differs from accepted summary')
        rendered=True
    return {
        'release':'0.10.0','video_id':video_id,
        'status':'MODEL_ONLY_LABELS_REPRODUCIBLE'+('_LABELED_MP4_VERIFIED' if rendered else '_SRT_READY'),
        'v091_lineage_status':lineage['status'],
        'source_windows':report['model']['window_count'],
        'predicted_noun_classes':expected['object_json']['distinct_top1_nouns'],
        'caption_count':expected['captions_json']['caption_count'],
        'uncertain_fraction':expected['review_json']['metrics']['uncertain_fraction'],
        'labeled_movie_verified':rendered,'labeled_seconds':duration,
        'annotation_gt_read_for_selection':False,
        'bounding_boxes_claimed':False,
        'official_video_label_produced':False,
    }

def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument('--video-id',default='P01_11');args=ap.parse_args()
    try:result=verify(ROOT,args.video_id)
    except (ValueError,OSError,KeyError,TypeError) as exc:
        print('V100_ACTION_OBJECT_AUDIT: BLOCKED',str(exc),file=sys.stderr);return 2
    print('V100_ACTION_OBJECT_AUDIT: PASS',result['status'])
    print('SOURCE_WINDOWS:',result['source_windows'])
    print('NOUN_LABELS:',result['predicted_noun_classes'])
    print('CAPTIONS:',result['caption_count'])
    print('LABELED_MOVIE_VERIFIED:',result['labeled_movie_verified'])
    return 0
if __name__=='__main__':raise SystemExit(main())
