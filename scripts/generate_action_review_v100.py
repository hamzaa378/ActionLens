"""Generate model-only action/object review and SRT without re-running the GPU."""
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
from actionlens.epic_tsm_v080 import write_json_atomic


def generate(root:Path,video_id:str='P01_11')->dict:
    # Audit existing immutable technical evidence before making anything new.
    lineage=audit(root,video_id=video_id,require_complete=True,verify_movie=True)
    if lineage['status']!='COMPLETE_TECHNICAL_LINEAGE_VERIFIED_NOT_CHALLENGE_READY':
        raise ValueError('v0.9.1 complete technical lineage required')
    model_path=root/f'outputs/v080_epic_tsm/{video_id}_tsm_windows.json'
    highlight_path=root/f'outputs/v090_epic_highlights/{video_id}_epic_highlights.json'
    model=json.loads(model_path.read_text(encoding='utf8'))
    summary=json.loads(highlight_path.read_text(encoding='utf8'))
    if model['raw_windows'][0]['video_id']!=video_id or summary['video_id']!=video_id:
        raise ValueError('Video ID mismatch')
    folder=root/'datasets/epic_kitchens/annotations_source'
    verbs=read_class_map(folder/'EPIC_100_verb_classes.csv')
    nouns=read_class_map(folder/'EPIC_100_noun_classes.csv')
    review=build_review(model,verbs,nouns)
    objects=build_object_index(model,nouns,summary['highlights'])
    captions=build_highlight_captions(model,summary['highlights'],verbs,nouns)
    model_sha=hashlib.sha256(model_path.read_bytes()).hexdigest()
    selection_sha=hashlib.sha256(highlight_path.read_bytes()).hexdigest()
    for output in (review,objects,captions):
        output['model_report_sha256']=model_sha
        output['highlight_selection_sha256']=selection_sha
        output['checkpoint_sha256']=model['model']['checkpoint_sha256']
    out=root/'outputs/v100_object_labels'
    out.mkdir(parents=True,exist_ok=True)
    files={
        'review_json':out/f'{video_id}_action_review.json',
        'review_csv':out/f'{video_id}_evidence_grid.csv',
        'review_html':out/f'{video_id}_action_review.html',
        'object_json':out/f'{video_id}_predicted_objects.json',
        'object_csv':out/f'{video_id}_predicted_objects.csv',
        'captions_json':out/f'{video_id}_highlight_captions.json',
        'captions_srt':out/f'{video_id}_labeled_preview.srt',
    }
    for kind,value in [('review_json',review),('object_json',objects),('captions_json',captions)]:
        write_json_atomic(files[kind],value)
    files['review_csv'].write_text(bins_csv(review),encoding='utf8',newline='')
    files['object_csv'].write_text(objects_csv(objects),encoding='utf8',newline='')
    html_text=review_html(review).replace('</body>',objects_html_section(objects)+'</body>')
    files['review_html'].write_text(html_text,encoding='utf8')
    files['captions_srt'].write_text(captions_srt(captions),encoding='utf8')
    return {'status':'MODEL_ONLY_REVIEW_AND_OBJECT_LABELS_READY',
            'video_id':video_id,'model_windows':len(model['raw_windows']),
            'approximate_events':len(review['proposed_events']),
            'distinct_predicted_nouns':objects['distinct_top1_nouns'],
            'objects_present_in_selected_intervals':objects['distinct_nouns_in_selected_highlights'],
            'captions':captions['caption_count'],
            'video_family_hypothesis':review['video_family_hypothesis']['candidate'],
            'official_video_label':'UNIMPLEMENTED',
            'bounding_boxes':'NOT_SUPPORTED_BY_TSM',
            'files':{k:str(v.resolve()) for k,v in files.items()}}


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--video-id',default='P01_11')
    args=ap.parse_args()
    try:report=generate(ROOT,args.video_id)
    except (OSError,ValueError,KeyError,RuntimeError,TypeError) as exc:
        print('V100_ACTION_OBJECT_LABELS: BLOCKED',str(exc),file=sys.stderr);return 2
    print('V100_ACTION_OBJECT_LABELS: PASS (MODEL NOUNS, NOT SPATIAL DETECTION)')
    for key in ('model_windows','approximate_events','distinct_predicted_nouns','objects_present_in_selected_intervals','captions','video_family_hypothesis'):
        print(key.upper()+':',report[key])
    print('TIMELINE_HTML:',report['files']['review_html'])
    print('OBJECT_INVENTORY:',report['files']['object_csv'])
    print('SUBTITLE_TRACK:',report['files']['captions_srt'])
    return 0

if __name__=='__main__':raise SystemExit(main())
