"""Real pretrained *generic* Kinetics-400 video classification, NOT EPIC verb/noun inference.

No annotation is read at inference time. The official torchvision R3D-18 weights
are only retrieved when the operator explicitly passes --allow-download.
Input MP4 is never changed, model weights live under the protected weights/ tree.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
from urllib.parse import urlparse
from .video_probe import probe_video
from .inference_progress import source_identity,load_progress,save_progress,ProgressMismatchError

MODEL_ID = 'torchvision_r3d18_kinetics400_v1'
MODEL_URL = 'https://download.pytorch.org/models/r3d_18-b3b3357e.pth'
WIDTH, HEIGHT, CLIP_FRAMES = 171, 128, 16


class ModelReadinessError(RuntimeError):
    pass


def bounded_windows(duration: float, *, window: float=4., stride: float=2., max_windows: int=8) -> list[tuple[float,float]]:
    """Independent of EPIC annotations; max_windows=0 is explicit full mode."""
    if not (math.isfinite(duration) and 1 <= duration <= 3600):
        raise ValueError('Source must be 1 to 3600 seconds')
    if not (0.5 <= window <= 30 and 0.25 <= stride <= window and 0 <= max_windows <= 2000):
        raise ValueError('Invalid window/stride/window-count configuration')
    starts=[]
    start=0.
    while start < duration-1e-7:
        end=min(start+window,duration)
        if end-start < 0.25: break
        starts.append((round(start,4),round(end,4)))
        if max_windows and len(starts) >= max_windows:break
        start+=stride
        if len(starts)>2000:raise ValueError('Excessive window count')
    return starts


def model_filename(url: str = MODEL_URL) -> str:
    # Strict provenance: only this official torchvision model is supported.
    if url != MODEL_URL:raise ValueError('Unapproved model URL')
    return Path(urlparse(url).path).name


def checkpoint_location(root: Path) -> Path:
    return root/'weights'/'torchhub'/'hub'/'checkpoints'/model_filename()


def checkpoint_status(root: Path, *, sha256_full: bool=False) -> dict[str,Any]:
    p=checkpoint_location(root)
    data={'model_id':MODEL_ID,'checkpoint':str(p),'present':p.is_file(),'size_bytes':p.stat().st_size if p.is_file() else 0,
          'expected_sha256_prefix':'b3b3357e','sha256':None,'checksum_prefix_pass':None}
    if p.is_file() and sha256_full:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        digest=h.hexdigest()
        data['sha256']=digest
        data['checksum_prefix_pass']=digest.startswith('b3b3357e')
    return data


def ffmpeg_decode_clip(video: Path, start: float, end: float, *, ffmpeg: str|None=None,
                       width:int=WIDTH,height:int=HEIGHT,nframes:int=CLIP_FRAMES) -> bytes:
    if not video.is_file():raise FileNotFoundError(video)
    if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end):
        raise ValueError('Invalid clip bounds')
    if (width,height,nframes)!=(WIDTH,HEIGHT,CLIP_FRAMES):raise ValueError('Unsupported decoder shape')
    exe=ffmpeg or shutil.which('ffmpeg')
    if not exe:raise ModelReadinessError('FFmpeg missing from PATH')
    fps=nframes/(end-start)
    cmd=[exe,'-hide_banner','-nostdin','-loglevel','error',
         '-ss',f'{start:.4f}','-i',str(video),'-t',f'{end-start:.4f}',
         '-map','0:v:0','-an','-vf',f'fps={fps:.8f},scale={width}:{height}:flags=bilinear,format=rgb24',
         '-frames:v',str(nframes),'-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    try:
        cp=subprocess.run(cmd,capture_output=True,timeout=180)
    except (OSError,subprocess.TimeoutExpired) as ex:raise ModelReadinessError(f'Decode failed: {ex}') from ex
    if cp.returncode:raise ModelReadinessError('FFmpeg clip decode returned error: '+cp.stderr.decode('utf8','replace')[-700:])
    framesize=width*height*3
    if not cp.stdout or len(cp.stdout)%framesize:
        raise ModelReadinessError('Empty/partial raw RGB frame output')
    count=len(cp.stdout)//framesize
    if count>nframes:raise ModelReadinessError('Decoder unexpectedly returned extra frames')
    return cp.stdout + cp.stdout[-framesize:]*(nframes-count)


def merge_generic_segments(rows:list[dict[str,Any]], *, min_confidence:float=.0) -> list[dict[str,Any]]:
    """Generate non-EPIC, generic labels for inspection only."""
    if not 0<=min_confidence<=1:raise ValueError('Invalid confidence threshold')
    items=[]
    for row in sorted(rows,key=lambda r:(r['start'],r['end'])):
        if row['top1_confidence'] < min_confidence:continue
        label=row['top1_label']; start=float(row['start']);end=float(row['end']);conf=float(row['top1_confidence'])
        if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end and 0<=conf<=1):
            raise ValueError('Malformed model predictions')
        if items and items[-1]['label']==label and start<=items[-1]['end']+1e-5:
            items[-1]['end']=max(items[-1]['end'],end)
            items[-1]['confidence_peak']=max(items[-1]['confidence_peak'],conf)
            items[-1]['windows']+=1
        else:
            items.append({'label':label,'start':start,'end':end,'confidence_peak':conf,'windows':1})
    return items


def _load_model(root:Path, allow_download:bool, device:str):
    try:
        import torch
        import torchvision
        from torchvision.models.video import r3d_18, R3D_18_Weights
    except ImportError as exc:
        raise ModelReadinessError('Missing torch/torchvision. Install using RUN_19_INSTALL_ML_DEPENDENCIES_WINDOWS.ps1') from exc
    torch_home=root/'weights'/'torchhub'
    torch_home.mkdir(parents=True,exist_ok=True)
    os.environ['TORCH_HOME']=str(torch_home)
    # torch.hub caches its directory; set it explicitly even if imported already.
    torch.hub.set_dir(str(torch_home/'hub'))
    p=checkpoint_location(root)
    if not p.is_file() and not allow_download:
        raise ModelReadinessError('Pretrained weights missing. Run RUN_20_PREPARE_R3D18_CHECKPOINT_FRESH_WINDOWS_CMD.cmd to opt in to download.')
    weights=R3D_18_Weights.KINETICS400_V1
    if weights.url!=MODEL_URL:raise ModelReadinessError('Torchvision checkpoint URL differs from audited official URL')
    # Refuse an existing corrupt/tampered weight file *before* torch deserialization.
    if p.is_file():
        pre_status=checkpoint_status(root,sha256_full=True)
        if not pre_status['checksum_prefix_pass']:
            raise ModelReadinessError('Cached checkpoint SHA-256 prefix mismatch; refusing model load')
    # weights resolves official URL and verifies the filename hash prefix at download.
    try:model=r3d_18(weights=weights,progress=True)
    except Exception as exc:
        raise ModelReadinessError('Failed to load official R3D-18 weights: '+str(exc)) from exc
    status=checkpoint_status(root,sha256_full=True)
    if not status['checksum_prefix_pass']:
        raise ModelReadinessError('Checkpoint SHA-256 prefix mismatch; refusing inference')
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise ModelReadinessError('CUDA requested but torch.cuda.is_available() is false')
    model=model.to(device).eval()
    return torch,torchvision,model,weights,device,status


def run_model(root:Path, video:Path, *, output_dir:Path, max_windows:int=8,
              allow_download:bool=False, device:str='auto', window:float=4.,stride:float=2.,
              resume:bool=True) -> dict[str,Any]:
    root=root.resolve();video=video.resolve();output_dir=output_dir.resolve()
    if not video.is_file():raise FileNotFoundError(video)
    if device not in ('cpu','cuda','auto'):raise ValueError('Invalid device')
    ffprobe=shutil.which('ffprobe');ffmpeg=shutil.which('ffmpeg')
    if not ffprobe or not ffmpeg:raise ModelReadinessError('FFmpeg and FFprobe required')
    probe=probe_video(video,ffprobe)
    if probe.get('probe_status')!='PROBED_UNVERIFIED':raise ModelReadinessError('Input video probe failed')
    duration=float(probe['duration_seconds'])
    intervals=bounded_windows(duration,window=window,stride=stride,max_windows=max_windows)
    torch,tv,model,weights,selected_device,ck=_load_model(root,allow_download,device)
    try:
        import numpy as np
    except ImportError as exc:raise ModelReadinessError('NumPy missing: install via ml installer') from exc
    transform=weights.transforms()
    categories=weights.meta['categories']
    output_dir.mkdir(parents=True,exist_ok=True)
    out=output_dir/f'{video.stem}_r3d18_kinetics_predictions.json'
    journal=output_dir/f'{video.stem}_r3d18_kinetics_predictions.partial.json'
    identity=source_identity(video,duration=duration,model_sha256=ck['sha256'],
                             window=window,stride=stride,expected_windows=len(intervals))
    if not resume and journal.is_file():
        raise ModelReadinessError('Progress journal already exists. Resume or archive it explicitly; it was not overwritten.')
    try:
        results=load_progress(journal,identity=identity,windows=intervals) if resume else []
    except ProgressMismatchError as exc:
        raise ModelReadinessError(str(exc)) from exc
    resumed=len(results)
    if resumed:
        print(f'R3D18_RESUME: {resumed}/{len(intervals)} verified previous windows; reusing protected journal',flush=True)
    start_wall=time.monotonic()
    for index,(begin,end) in enumerate(intervals,1):
        if index<=resumed:continue
        raw=ffmpeg_decode_clip(video,begin,end,ffmpeg=ffmpeg)
        frames=np.frombuffer(raw,dtype=np.uint8).reshape(CLIP_FRAMES,HEIGHT,WIDTH,3).copy()
        tensor=torch.from_numpy(frames).permute(0,3,1,2)
        x=transform(tensor).unsqueeze(0).to(selected_device)
        with torch.inference_mode():
            logits=model(x)
            probabilities=torch.softmax(logits,dim=1)[0]
            scores,indices=torch.topk(probabilities,min(5,len(categories)))
        top5=[{'class_id':int(i),'label':categories[int(i)],'confidence':round(float(s),7)} for s,i in zip(scores.cpu().tolist(),indices.cpu().tolist())]
        results.append({'window_index':index-1,'start':begin,'end':end,'top1_label':top5[0]['label'],
                        'top1_class_id':top5[0]['class_id'],'top1_confidence':top5[0]['confidence'],'top5':top5})
        print(f'R3D18_WINDOW: {index}/{len(intervals)} {begin:.2f}-{end:.2f}s '+top5[0]['label']+f' confidence={top5[0]["confidence"]:.4f}',flush=True)
        save_progress(journal,identity=identity,predictions=results)
    elapsed=time.monotonic()-start_wall
    result={'release':'0.6.0','model_id':MODEL_ID,'label_space':'KINETICS_400_NOT_EPIC_VERB_NOUN',
            'status':'GENERIC_PRETRAINED_VIDEO_INFERENCE_NOT_CHALLENGE_READY','video_id':video.stem,
            'video_path':str(video),'duration_seconds':duration,'device':selected_device,
            'model_weights':ck,'torch_version':torch.__version__,'torchvision_version':tv.__version__,
            'window_duration_seconds':window,'stride_seconds':stride,'window_count':len(results),
            'resumed_previous_windows':resumed,'resume_journal':str(journal),
            'full_video_processed':intervals[-1][1]>=duration-1e-5,
            'runtime_seconds':round(elapsed,3),'predictions':results,
            'generic_temporal_segments':merge_generic_segments(results),
            'warning':'Kinetics-400 labels cannot be substituted for EPIC verb/noun pairs; NO official action mAP, EPIC accuracy, or challenge-ready actions claimed.'}
    temp=out.with_name(out.name+'.tmp')
    try:
        temp.write_text(json.dumps(result,indent=2,default=str)+'\n',encoding='utf8')
        temp.replace(out)
    finally:
        if temp.is_file():temp.unlink()
    # The partial state is no longer needed only after the complete report is persisted.
    if journal.is_file():journal.unlink()
    return {'result':result,'report_path':out}
