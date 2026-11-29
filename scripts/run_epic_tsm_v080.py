"""EPIC-100 TSM checkpoint survey and opt-in native inference.

No validation annotations are loaded for predicting events. All outputs use
an independent model checkpoint, and label mapping uses class-list files only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_tsm_v080 import (
    survey_checkpoint,safe_checkpoint,sha256_file,load_official_tsm,
    decode_eight_frames,normalize_rgb_frames,rank_pair_logits,
    write_json_atomic,TSMCompatibilityError,VERBS,NOUNS,CLASSES,load_tsm_progress,save_tsm_progress,
)
from actionlens.pretrained_video import bounded_windows
from actionlens.inference_progress import source_identity
from actionlens.video_probe import probe_video
from actionlens.epic_actions import read_class_map
from actionlens.epic_bridge import package_epic_predictions
from actionlens.action_eval import validate_predictions


def model_origin(repo:Path)->dict:
    proc=subprocess.run(['git','-C',str(repo),'remote','get-url','origin'],capture_output=True,text=True,timeout=15)
    if proc.returncode or proc.stdout.strip().rstrip('/').removesuffix('.git')!='https://github.com/epic-kitchens/C1-Action-Recognition-TSN-TRN-TSM':
        raise TSMCompatibilityError('The cloned model source must have the official EPIC-KITCHENS Git origin')
    rev=subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True,text=True,timeout=15)
    if rev.returncode or len(rev.stdout.strip())!=40:
        raise TSMCompatibilityError('Cannot identify official model source revision')
    return {'remote':proc.stdout.strip(),'commit':rev.stdout.strip()}


def segments_from_windows(rows:list[dict], *, duration:float, stride:float, min_conf:float=0.0) -> list[dict]:
    """Approximate temporal detections from clip-level predictions.

    Each prediction receives a stride-sized interval about the center of its
    input window. Merge adjacent windows sharing an identical predicted pair.
    This is pseudo-localisation, NOT accurate action-boundary detection.
    """
    if not (0 <= min_conf < 1):raise ValueError('Invalid minimum confidence')
    if not (0 < stride <= duration):raise ValueError('Invalid stride')
    events=[]
    for row in rows:
        if row['confidence']<min_conf:continue
        center=(float(row['window_start'])+float(row['window_end']))/2
        start=max(0.,center-stride/2)
        end=min(duration,center+stride/2)
        if end<=start:continue
        item={'video_id':row['video_id'],'start':round(start,5),'end':round(end,5),
              'verb_class':row['verb_class'],'noun_class':row['noun_class'],
              'confidence':float(row['confidence'])}
        if events and (events[-1]['verb_class'],events[-1]['noun_class'])==(item['verb_class'],item['noun_class']) and start<=events[-1]['end']+1e-4:
            events[-1]['end']=round(max(end,events[-1]['end']),5)
            events[-1]['confidence']=max(events[-1]['confidence'],item['confidence'])
        else:events.append(item)
    return validate_predictions(events,video_id=rows[0]['video_id'],duration=duration) if rows else []


def inference(checkpoint:Path,repo:Path,video:Path, *,max_windows:int=8,device:str='auto',window:float=4.,stride:float=2.,output_dir:Path):
    import torch
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise TSMCompatibilityError('FFmpeg/FFprobe missing')
    if not video.is_file():raise TSMCompatibilityError(f'Video not found: {video}')
    if not (window>0 and stride>0 and 0<=max_windows<=10_000):
        raise TSMCompatibilityError('Invalid window/stride/limit')
    source=model_origin(repo)
    probe=probe_video(video,shutil.which('ffprobe'))
    if probe.get('probe_status')!='PROBED_UNVERIFIED':
        raise TSMCompatibilityError('FFprobe rejected input')
    duration=float(probe['duration_seconds'])
    intervals=bounded_windows(duration,window=window,stride=stride,max_windows=max_windows)
    if not intervals:raise TSMCompatibilityError('No inference windows')
    checksum=sha256_file(checkpoint)
    state=safe_checkpoint(checkpoint)
    selected_device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    net,prefix=load_official_tsm(repo,state,device=selected_device)
    verbs=read_class_map(ROOT/'datasets/epic_kitchens/annotations_source/EPIC_100_verb_classes.csv')
    nouns=read_class_map(ROOT/'datasets/epic_kitchens/annotations_source/EPIC_100_noun_classes.csv')
    if set(verbs)!=set(range(VERBS)) or set(nouns)!=set(range(NOUNS)):
        raise TSMCompatibilityError('Official class mapping does not match 97 verbs and 300 nouns')
    output_dir.mkdir(parents=True,exist_ok=True)
    identity=source_identity(video,duration=duration,model_sha256=checksum,window=window,stride=stride,expected_windows=len(intervals))
    identity['official_source_commit']=source['commit']
    identity['model_id']='OFFICIAL_EPIC100_TSM_RGB_STRICT_WEIGHTS_ONLY'
    journal=output_dir/f'{video.stem}_tsm_predictions.partial.json'
    rows=load_tsm_progress(journal,identity,intervals)
    resumed=len(rows)
    if resumed:print(f'TSM_RESUME: {resumed}/{len(intervals)} windows from protected journal',flush=True)
    t0=time.monotonic()
    for idx,(begin,end) in enumerate(intervals,1):
        if idx<=resumed:continue
        frames=decode_eight_frames(video,begin,end,width=probe['width'],height=probe['height'],ffmpeg=shutil.which('ffmpeg'))
        x=normalize_rgb_frames(frames,torch).to(selected_device)
        with torch.inference_mode():
            logits=net(x)
            top=rank_pair_logits(logits,torch,top_k=5)
        row={'video_id':video.stem,'window_index':idx-1,'window_start':begin,'window_end':end,
             'verb_class':top[0]['verb_class'],'noun_class':top[0]['noun_class'],
             'confidence':top[0]['confidence'],'top5':top}
        rows.append(row)
        save_tsm_progress(journal,identity,rows)
        print(f'TSM_WINDOW: {idx}/{len(intervals)} {begin:.2f}-{end:.2f}s '+
              verbs[row['verb_class']]['key']+' / '+nouns[row['noun_class']]['key']+
              f' confidence={row["confidence"]:.5f}',flush=True)
    events=segments_from_windows(rows,duration=duration,stride=stride)
    full=intervals[-1][1]>=duration-1e-5
    model_id='OFFICIAL_EPIC100_TSM_RGB_STRICT_WEIGHTS_ONLY'
    meta={'model_name':model_id,'checkpoint_sha256':checksum,'source':source,
          'prefix_removed':prefix,'device':selected_device,
          'torch_version':torch.__version__,'full_video_processed':full,
          'video_duration':duration,'window_seconds':window,'stride_seconds':stride,
          'window_count':len(rows),'resumed_windows':resumed,'predicted_segments':len(events),
          'runtime_seconds':round(time.monotonic()-t0,3),
          'preprocessing':{'frames':8,'center_crop':224,'short_side':256,
                           'mean':[.485,.456,.406],'std':[.485,.456,.406]},
          'warning':'Clip predictions with stride-derived boundaries are approximate temporal localization.'}
    output_dir.mkdir(parents=True,exist_ok=True)
    windows_path=output_dir/f'{video.stem}_tsm_windows.json'
    write_json_atomic(windows_path,{'release':'0.8.0','status':'MODEL_INFERENCE_COMPLETED_EPIC_LABELS',
                                   'model':meta,'raw_windows':rows,'event_predictions':events})
    jsonl=output_dir/f'{video.stem}_tsm_detections.jsonl'
    jsonl.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in events),encoding='utf8')
    provenance={'source_kind':'MODEL_GENERATED_EPIC_100','video_id':video.stem,
                'time_source':'MODEL_PREDICTED_INDEPENDENT_OF_ANNOTATION_BOUNDARIES',
                'checkpoint_sha256':checksum,'model_name':model_id,
                'official_git_commit':source['commit'],
                'status':'GENERATED_BY_V080_INFERENCE_WITH_STRIDE_DERIVED_TEMPORAL_BOUNDARIES',
                'warnings':['No GT annotation was loaded for model inference',
                            'This report is not a proof of organizer-compliant temporal localization']}
    write_json_atomic(jsonl.with_suffix('.jsonl.provenance.json'),provenance)
    if full:
        packaged=package_epic_predictions(events,model_meta=meta,video_id=video.stem,duration=duration,
                                          verb_classes=ROOT/'datasets/epic_kitchens/annotations_source/EPIC_100_verb_classes.csv',
                                          noun_classes=ROOT/'datasets/epic_kitchens/annotations_source/EPIC_100_noun_classes.csv',
                                          ratio=.15,label='UNKNOWN')
        out=output_dir/f'{video.stem}_tsm_highlights.json'
        write_json_atomic(out,packaged['output'])
        write_json_atomic(output_dir/f'{video.stem}_tsm_highlights_diagnostics.json',packaged['diagnostic'])
    if journal.is_file():journal.unlink()
    return {'model':meta,'windows_path':str(windows_path),'detections_jsonl':str(jsonl)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('survey','infer'),default='survey')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'weights/epic100/tsm_rgb.ckpt')
    p.add_argument('--repo',type=Path,default=ROOT/'tools/epic100_official_action_models')
    p.add_argument('--video',type=Path,default=ROOT/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P01/videos/P01_11.MP4')
    p.add_argument('--max-windows',type=int,default=8,help='0 means full video')
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/v080_epic_tsm')
    args=p.parse_args()
    if args.mode=='survey':
        status=survey_checkpoint(args.checkpoint,ROOT/'reports/v080/tsm_weights_only_survey.json')
        print('V080_TSM_SAFE_SURVEY:',status['status'])
        print('REPORT:',ROOT/'reports/v080/tsm_weights_only_survey.json')
        return 0 if status['status']=='SAFE_TENSORS_INSPECTED_NOT_MODEL_INFERENCE' else 2
    try:
        result=inference(args.checkpoint,args.repo,args.video,max_windows=args.max_windows,
                         device=args.device,output_dir=args.output_dir)
    except (TSMCompatibilityError,ValueError,OSError,ImportError,RuntimeError) as exc:
        report={'release':'0.8.0','status':'EPIC_TSM_INFERENCE_BLOCKED',
                'reason':str(exc),'model_predictions_generated':False}
        write_json_atomic(ROOT/'reports/v080/tsm_inference_status.json',report)
        print('V080_TSM_INFERENCE: BLOCKED',str(exc),file=sys.stderr)
        return 2
    write_json_atomic(ROOT/'reports/v080/tsm_inference_status.json',
                      {'release':'0.8.0','status':'EPIC_TSM_INFERENCE_COMPLETED',**result})
    print('V080_TSM_INFERENCE: PASS real EPIC TSM logits; timeline approximate')
    print('WINDOWS:',result['model']['window_count'],'DEVICE:',result['model']['device'])
    print('OUTPUT:',result['windows_path'])
    return 0
if __name__=='__main__':raise SystemExit(main())
