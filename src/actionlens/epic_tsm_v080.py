"""Opt-in EPIC-100 TSM RGB checkpoint inspection and real model adapter.

This never loads a checkpoint with pickle (weights_only=False), and NEVER uses
EPIC ground-truth annotations to produce predicted verb/noun labels or timing.
The official cloned research source is imported ONLY in explicit --infer mode.
Unverified checkpoint layouts are blocked, not silently partially loaded.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping

OFFICIAL_MEAN = (0.485, 0.456, 0.406)
OFFICIAL_STD = (0.485, 0.456, 0.406)  # EPIC-100 original TSM checkpoint, not ImageNet std
FRAMES = 8
VERBS = 97
NOUNS = 300
CLASSES = VERBS + NOUNS

class TSMCompatibilityError(RuntimeError):
    pass


def sha256_file(path:Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(4*1024*1024),b''):
            h.update(data)
    return h.hexdigest()


def safe_checkpoint(path:Path):
    """Weights-only deserialization; reject custom Python object pickles.

    torch.load's weights_only restricted loader is used, not full pickle. If a
    legacy Lightning checkpoint cannot be read this way, stop and report it.
    """
    if not path.is_file() or path.stat().st_size < 1024:
        raise TSMCompatibilityError('EPIC checkpoint missing or too small')
    try:
        import torch
    except ImportError as exc:
        raise TSMCompatibilityError('PyTorch not installed in project venv') from exc
    try:
        artifact=torch.load(str(path),map_location='cpu',weights_only=True)
    except Exception as exc:
        raise TSMCompatibilityError('Restricted weights-only read blocked: '+str(exc)[:320]) from exc
    if not isinstance(artifact, Mapping):
        raise TSMCompatibilityError('Checkpoint is not a mapping')
    state=artifact.get('state_dict',artifact)
    if not isinstance(state, Mapping) or not state:
        raise TSMCompatibilityError('Checkpoint lacks state_dict mapping')
    if not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in state.items()):
        raise TSMCompatibilityError('Checkpoint contains non-tensor state items')
    return dict(state)


def summarize_state(state:Mapping[str,Any]) -> dict[str,Any]:
    """Inspect tensor shapes without incorrectly rejecting valid zero-D BN counters.

    Scalar `*.num_batches_tracked` is a standard torch BatchNorm counter with
    shape `torch.Size([])`. Model-loading compatibility is checked separately.
    This function never runs model inference and never modifies weights.
    """
    if not state:
        raise TSMCompatibilityError('Empty state_dict')
    heads=[]; prefixes={}; samples=[]; scalars=[]
    for key, tensor in state.items():
        if not isinstance(key,str) or not key:
            raise TSMCompatibilityError('Invalid checkpoint tensor key')
        try:
            shape=tuple(int(n) for n in tensor.shape)
        except (AttributeError,TypeError,ValueError) as exc:
            raise TSMCompatibilityError(f'Invalid tensor shape for {key}') from exc
        if len(shape)>6 or any(n<=0 or n>100_000_000 for n in shape):
            raise TSMCompatibilityError(f'Invalid tensor shape for {key}: {shape}')
        if len(shape)==0:
            # A shape of () is a valid zero-dimensional tensor, typically a
            # BatchNorm num_batches_tracked scalar. Preserve it in the survey.
            scalars.append(key)
        prefixes[key.split('.')[0]]=prefixes.get(key.split('.')[0],0)+1
        if len(shape)==2 and shape[0] in (VERBS,NOUNS,CLASSES):
            heads.append({'key':key,'shape':list(shape)})
        if len(samples)<12:
            samples.append({'key':key,'shape':list(shape)})
    return {'tensor_count':len(state),
            'scalar_tensor_count':len(scalars),
            'scalar_tensor_keys_sample':scalars[:16],
            'top_key_prefixes':prefixes,
            'candidate_classifier_heads':heads,
            'first_tensors':samples,
            'expected_verb_classes':VERBS,'expected_noun_classes':NOUNS,
            'notes':'A scalar BatchNorm counter is legal. Architecture matching and strict weight loading are separate gates.'}


def exact_prefix_mapping(checkpoint:Mapping[str,Any], model_state:Mapping[str,Any]):
    """Find a whole-checkpoint prefix removable without partial weights loads.

    Multi-task wrapper heads are represented by separate parameters, so if
    those do not match the official TSM model we deliberately block inference.
    """
    expected=set(model_state)
    if not expected:raise TSMCompatibilityError('Empty model state')
    actual=set(checkpoint)
    candidates={''}
    for key in actual:
        for n,c in enumerate(key):
            if c=='.':candidates.add(key[:n+1])
    for prefix in sorted(candidates,key=lambda x:(len(x),x)):
        mapped={k[len(prefix):]:v for k,v in checkpoint.items() if k.startswith(prefix)}
        if set(mapped)!=expected:continue
        problems=[k for k in expected if tuple(mapped[k].shape)!=tuple(model_state[k].shape)]
        if not problems:return prefix,mapped
    raise TSMCompatibilityError('No exact prefix-only checkpoint-to-model state mapping. Do not use strict=False or random heads.')


def normalize_rgb_frames(frames,torch):
    """RGB N,T,3,H,W or T,3,H,W => one TSM RGB tensor with 24 channels."""
    if frames.ndim == 4:frames=frames.unsqueeze(0)
    if frames.ndim!=5 or frames.shape[1]!=FRAMES or frames.shape[2]!=3:
        raise TSMCompatibilityError('Expected 8 RGB frames with shape [1,8,3,H,W]')
    if tuple(frames.shape[-2:])!=(224,224):
        raise TSMCompatibilityError('Expected official center-crop 224x224')
    x=frames.to(dtype=torch.float32)/255.
    m=torch.tensor(OFFICIAL_MEAN,dtype=x.dtype,device=x.device).view(1,1,3,1,1)
    s=torch.tensor(OFFICIAL_STD,dtype=x.dtype,device=x.device).view(1,1,3,1,1)
    return ((x-m)/s).reshape(1,FRAMES*3,224,224)


def center_crop_shape(width:int,height:int,short_side:int=256)->tuple[int,int]:
    if width<=0 or height<=0:raise ValueError('Invalid video size')
    if width<=height:
        return short_side, max(short_side,round(height*short_side/width))
    return max(short_side,round(width*short_side/height)),short_side


def decode_eight_frames(video:Path,start:float,end:float,*,width:int,height:int,ffmpeg:str):
    """Downsample once via FFmpeg, preserve aspect ratio; center-crop in PIL."""
    if not video.is_file() or not (0<=start<end) or not all(map(math.isfinite,(start,end))):
        raise TSMCompatibilityError('Invalid video/clip bounds')
    try:
        import numpy as np
        from PIL import Image
        import torch
    except ImportError as exc:
        raise TSMCompatibilityError('Need NumPy, Pillow and PyTorch') from exc
    w,h=center_crop_shape(width,height)
    fps=FRAMES/(end-start)
    cmd=[ffmpeg,'-hide_banner','-nostdin','-loglevel','error','-ss',f'{start:.5f}',
         '-i',str(video),'-t',f'{end-start:.5f}','-map','0:v:0','-an',
         '-vf',f'fps={fps:.9f},scale={w}:{h}:flags=bilinear,format=rgb24',
         '-frames:v',str(FRAMES),'-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    try:cp=subprocess.run(cmd,capture_output=True,timeout=180)
    except (OSError,subprocess.TimeoutExpired) as exc:
        raise TSMCompatibilityError('FFmpeg decode error: '+str(exc)) from exc
    if cp.returncode:
        raise TSMCompatibilityError('FFmpeg decode failed: '+cp.stderr.decode('utf8','replace')[-500:])
    framebytes=w*h*3
    if not cp.stdout or len(cp.stdout)%framebytes:
        raise TSMCompatibilityError('FFmpeg produced incomplete raw frames')
    count=len(cp.stdout)//framebytes
    if count>FRAMES:raise TSMCompatibilityError('Unexpected extra frames')
    raw=np.frombuffer(cp.stdout,dtype=np.uint8).reshape(count,h,w,3)
    cropped=[]
    x=(w-224)//2;y=(h-224)//2
    for frame in raw:
        image=Image.fromarray(frame,'RGB')
        cropped.append(np.asarray(image.crop((x,y,x+224,y+224)),dtype=np.uint8).copy())
    while len(cropped)<FRAMES:cropped.append(cropped[-1].copy())
    return torch.from_numpy(np.stack(cropped)).permute(0,3,1,2).contiguous()


def rank_pair_logits(logits,torch,top_k:int=5):
    """TSM joint 397-dimensional logits: verb logits then noun logits.

    This layout is only used after strict checkpoint architecture matching and
    must be confirmed from the official original model implementation on device.
    """
    if logits.ndim==2 and logits.shape[0]==1:logits=logits[0]
    if logits.ndim!=1 or logits.shape[0]!=CLASSES:
        raise TSMCompatibilityError('Expected exactly 397 logits: 97 verbs followed by 300 nouns')
    if not torch.isfinite(logits).all():raise TSMCompatibilityError('Model emitted nonfinite logits')
    pv=torch.softmax(logits[:VERBS],dim=0)
    pn=torch.softmax(logits[VERBS:],dim=0)
    score=pv[:,None]*pn[None,:]
    values,ids=score.flatten().topk(min(top_k,score.numel()))
    return [{'verb_class':int(i//NOUNS),'noun_class':int(i%NOUNS),
             'confidence':round(float(s),8)} for s,i in zip(values.cpu().tolist(),ids.cpu().tolist())]


def load_official_tsm(repo:Path, state:Mapping[str,Any],*, device:str='cpu'):
    """Opt-in import of user's separately cloned official EPIC research source.

    Block legacy dependency failures and every partial/mismatched state load.
    Never request pretrained backbone weights from external URLs.
    """
    try:import torch
    except ImportError as exc:raise TSMCompatibilityError('PyTorch missing') from exc
    if device=='cuda' and not torch.cuda.is_available():raise TSMCompatibilityError('CUDA unavailable')
    if not (repo/'src/models/tsm.py').is_file() or not (repo/'src/ops/temporal_shift.py').is_file():
        raise TSMCompatibilityError('Official EPIC TSM model source not found')
    sys.path.insert(0,str(repo/'src'))
    try:
        from models.tsm import TSM
        # ImageNet and Kinetics initialisation disabled: no network requests.
        network=TSM(num_class=CLASSES,num_segments=FRAMES,modality='RGB',
                    base_model='resnet50',dropout=0.7,partial_bn=True,
                    pretrained=None,shift_div=8,non_local=False,temporal_pool=False)
        prefix,mapped=exact_prefix_mapping(state,network.state_dict())
        network.load_state_dict(mapped, strict=True)
        # The pinned EPIC TSM research code overrides train() without returning
        # self. torch.nn.Module.eval() delegates to train(False), so its return
        # value is None for that class. Never chain or assign .eval() here.
        network = network.to(device)
        network.eval()
        if not isinstance(network, torch.nn.Module):
            raise TSMCompatibilityError('Original TSM model object was lost after device/eval setup')
        if network.training:
            raise TSMCompatibilityError('Original TSM model did not enter evaluation mode')
        return network, prefix
    except TSMCompatibilityError:raise
    except Exception as exc:
        raise TSMCompatibilityError('Official TSM compatibility blocked: '+str(exc)[:500]) from exc
    finally:
        sys.path.remove(str(repo/'src'))


def write_json_atomic(path:Path,data:dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    os.replace(tmp,path)


def survey_checkpoint(checkpoint:Path,report:Path)->dict:
    data={'release':'0.8.0','checkpoint_path':str(checkpoint),'checkpoint_found':checkpoint.is_file(),
          'status':'CHECKPOINT_NOT_FOUND','safe_loader':'torch.load(weights_only=True, map_location=cpu)',
          'model_inference':'NOT_RUN','warning':'A locally calculated SHA-256 is not an official signature.'}
    if checkpoint.is_file():
        data['checkpoint_size']=checkpoint.stat().st_size
        data['checkpoint_sha256']=sha256_file(checkpoint)
        try:
            state=safe_checkpoint(checkpoint)
            data['tensor_survey']=summarize_state(state)
            data['status']='SAFE_TENSORS_INSPECTED_NOT_MODEL_INFERENCE'
        except TSMCompatibilityError as exc:
            data['status']='WEIGHTS_ONLY_COMPATIBILITY_BLOCKED'
            data['blocker']=str(exc)
    write_json_atomic(report,data)
    return data


def load_tsm_progress(path:Path,identity:dict,windows:list[tuple[float,float]])->list[dict]:
    """Resume only when original video/ckpt/config identity match exactly."""
    if not path.is_file():return []
    try:data=json.loads(path.read_text(encoding='utf8'))
    except (OSError,ValueError) as exc:raise TSMCompatibilityError('Cannot read TSM progress journal: '+str(exc)) from exc
    if data.get('status')!='INCOMPLETE_EPIC_TSM_INFERENCE' or data.get('identity')!=identity:
        raise TSMCompatibilityError('Progress journal belongs to another video/checkpoint/configuration. Move it aside manually; not overwritten.')
    rows=data.get('rows')
    if not isinstance(rows,list) or len(rows)>len(windows):
        raise TSMCompatibilityError('Malformed progress journal rows')
    for i,r in enumerate(rows):
        if not isinstance(r,dict) or r.get('window_index')!=i or r.get('window_start')!=windows[i][0] or r.get('window_end')!=windows[i][1]:
            raise TSMCompatibilityError('Progress journal index/time mismatch')
        if not all(isinstance(r.get(k),int) for k in ('verb_class','noun_class')) or not (0<=r['verb_class']<VERBS and 0<=r['noun_class']<NOUNS):
            raise TSMCompatibilityError('Progress journal invalid classes')
        if not isinstance(r.get('confidence'),(int,float)) or not math.isfinite(r['confidence']) or not 0<=r['confidence']<=1:
            raise TSMCompatibilityError('Progress journal invalid confidence')
    return rows


def save_tsm_progress(path:Path,identity:dict,rows:list[dict]):
    write_json_atomic(path,{'status':'INCOMPLETE_EPIC_TSM_INFERENCE','identity':identity,'rows':rows})
