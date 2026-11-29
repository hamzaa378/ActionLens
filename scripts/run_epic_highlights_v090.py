"""v0.9.0: select and optionally export original-footage EPIC TSM highlights.

Inference report must be full-video, independently generated, and backed by
matching on-disk checkpoint and JSONL provenance. This script never reads GT.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_bridge import load_epic_model_predictions
from actionlens.epic_actions import read_class_map
from actionlens.epic_selection_v090 import select_epic_diverse,validate_full_windows,EPICSelectionError
from actionlens.epic_tsm_v080 import sha256_file,write_json_atomic
from actionlens.video_baseline import encode_highlights,require_video_tools
from actionlens.video_probe import probe_video


def select_and_export(prediction_path:Path, video_path:Path, checkpoint:Path, output_dir:Path,
                      *, render:bool=False, ratio:float=.15, reserve:float=.25)->dict:
    model_report=json.loads(prediction_path.read_text(encoding='utf8'))
    windows,duration,complete=validate_full_windows(model_report)
    if not complete:raise EPICSelectionError('Complete full-video predictions required')
    video_id=windows[0]['video_id']
    if video_id!=video_path.stem:
        raise EPICSelectionError('Prediction video ID does not match source file')
    expected_digest=model_report['model']['checkpoint_sha256']
    if sha256_file(checkpoint)!=expected_digest:
        raise EPICSelectionError('Checkpoint has changed since model inference')
    detections=prediction_path.with_name(video_id+'_tsm_detections.jsonl')
    predicted,provenance=load_epic_model_predictions(detections,video_id=video_id,duration=duration,
                         checkpoint_sha256=expected_digest,model_name=model_report['model']['model_name'])
    if predicted!=model_report.get('event_predictions'):
        raise EPICSelectionError('Independent detections JSONL disagrees with raw model report')
    ffmpeg,ffprobe=require_video_tools()
    source_probe=probe_video(video_path,ffprobe)
    if source_probe.get('probe_status')!='PROBED_UNVERIFIED':
        raise EPICSelectionError('Original video cannot be probed')
    if abs(source_probe['duration_seconds']-duration)>.10:
        raise EPICSelectionError('Video duration differs from original model inference')
    selected=select_epic_diverse(model_report,ratio=ratio,reserve_seconds=reserve)
    verbs=read_class_map(ROOT/'datasets/epic_kitchens/annotations_source/EPIC_100_verb_classes.csv')
    nouns=read_class_map(ROOT/'datasets/epic_kitchens/annotations_source/EPIC_100_noun_classes.csv')
    if set(verbs)!=set(range(97)) or set(nouns)!=set(range(300)):
        raise EPICSelectionError('Official EPIC vocabularies incomplete')
    for p in predicted:
        if p['verb_class'] not in verbs or p['noun_class'] not in nouns:
            raise EPICSelectionError('Prediction ID outside EPIC vocabulary')
    output={'video_id':video_id,'label':'UNKNOWN_VIDEO_CATEGORY',
            'actions':[{'verb':verbs[p['verb_class']]['key'],
                        'noun':nouns[p['noun_class']]['key'],
                        'start':round(p['start'],4),'end':round(p['end'],4)} for p in predicted],
            'highlights':selected['highlights']}
    output_dir.mkdir(parents=True,exist_ok=True)
    output_path=output_dir/(video_id+'_epic_highlights.json')
    diagnostic_path=output_dir/(video_id+'_epic_highlights_diagnostics.json')
    mp4=output_dir/(video_id+'_epic_highlights.mp4')
    diag={'release':'0.9.0','status':'EPIC_TSM_FULL_MODEL_SELECTION_NOT_CHALLENGE_READY',
          'original_video':str(video_path.resolve()),'source_probe':source_probe,
          'model_report':str(prediction_path.resolve()),
          'model_report_sha256':hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
          'model_id':model_report['model']['model_name'],
          'checkpoint_sha256':expected_digest,'model_window_count':len(windows),
          'detections_provenance':provenance,
          'selection':{k:v for k,v in selected.items() if k!='highlights'},
          'encoded_video':None,'encoded_probe':None,
          'warning':'Independent EPIC verb/noun logits; approximate stride-localised actions. '
                    'UNKNOWN video label; not an official challenge score or FPVSum summary F1.'}
    if render:
        if not output['highlights']:
            raise EPICSelectionError('No highlights to render')
        try:
            encode_highlights(video_path,mp4,selected['highlights'],ffmpeg,
                              audio=bool(source_probe.get('has_audio')))
            exported=probe_video(mp4,ffprobe)
            if exported.get('probe_status')!='PROBED_UNVERIFIED':
                raise EPICSelectionError('Cannot verify encoded MP4')
            if exported['duration_seconds']>duration*ratio+.002:
                raise EPICSelectionError(f'Encoded MP4 {exported["duration_seconds"]:.4f}s exceeds '
                                         f'{duration*ratio:.4f}s budget; output rejected')
            diag['encoded_video']=str(mp4);diag['encoded_probe']=exported
        except Exception:
            # Do not leave an invalid MP4 that could be mistaken for completed export.
            mp4.unlink(missing_ok=True)
            raise
    write_json_atomic(output_path,output)
    write_json_atomic(diagnostic_path,diag)
    return {'output':str(output_path),'diagnostics':str(diagnostic_path),
            'mp4':str(mp4) if render else None,'selection':selected}


def main()->int:
    p=argparse.ArgumentParser()
    p.add_argument('--predictions',type=Path,default=ROOT/'outputs/v080_epic_tsm/P01_11_tsm_windows.json')
    p.add_argument('--video',type=Path,default=ROOT/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P01/videos/P01_11.MP4')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'weights/epic100/tsm_rgb.ckpt')
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/v090_epic_highlights')
    p.add_argument('--render',action='store_true')
    p.add_argument('--ratio',type=float,default=.15)
    p.add_argument('--reserve',type=float,default=.25)
    a=p.parse_args()
    try:
        result=select_and_export(a.predictions,a.video,a.checkpoint,a.output_dir,
                                 render=a.render,ratio=a.ratio,reserve=a.reserve)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        print('V090_EPIC_HIGHLIGHTS: BLOCKED',str(exc),file=sys.stderr)
        return 2
    print('V090_EPIC_HIGHLIGHTS: PASS (EPIC MODEL, NOT OFFICIAL CHALLENGE SCORE)')
    print('SELECTED_SECONDS:',result['selection']['selected_seconds'])
    print('CHALLENGE_BUDGET:',result['selection']['challenge_budget_seconds'])
    print('MODEL_WINDOWS:',result['selection']['source_window_count'])
    print('OUTPUT_JSON:',result['output'])
    if result['mp4']:print('OUTPUT_MP4:',result['mp4'])
    print('DIAGNOSTICS:',result['diagnostics'])
    return 0

if __name__=='__main__':raise SystemExit(main())
