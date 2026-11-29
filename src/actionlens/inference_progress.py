"""Crash-safe, provenance-checked progress journal for expensive GPU window inference.

Journals are NOT predictions until the final whole-video output passes all gates.
Use the same source path, size, mtime, model hash and window settings to resume.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any


class ProgressMismatchError(ValueError):
    pass


def source_identity(video:Path, *, duration:float, model_sha256:str,
                    window:float,stride:float, expected_windows:int) -> dict[str,Any]:
    stat=video.stat()
    if not (len(model_sha256)==64 and all(c in '0123456789abcdef' for c in model_sha256.lower())):
        raise ValueError('Need full checkpoint digest for resume')
    if not (math.isfinite(duration) and duration>0):raise ValueError('Invalid duration')
    return {'video_path':str(video.resolve()),'video_size_bytes':stat.st_size,
            'video_mtime_ns':stat.st_mtime_ns,'duration_seconds':round(duration,6),
            'checkpoint_sha256':model_sha256.lower(),'window_seconds':window,
            'stride_seconds':stride,'expected_windows':expected_windows}


def load_progress(path:Path, *, identity:dict, windows:list[tuple[float,float]]) -> list[dict]:
    if not path.is_file():return []
    data=json.loads(path.read_text(encoding='utf8'))
    if data.get('status')!='INCOMPLETE_INFERENCE_JOURNAL' or data.get('identity')!=identity:
        raise ProgressMismatchError('Saved inference journal belongs to another video/model/settings. Preserve or rename it explicitly; not overwritten.')
    preds=data.get('predictions')
    if not isinstance(preds,list) or len(preds)>len(windows):
        raise ProgressMismatchError('Malformed prediction journal')
    for i,p in enumerate(preds):
        start,end=windows[i]
        if (not isinstance(p,dict) or p.get('window_index')!=i or
            p.get('start')!=start or p.get('end')!=end or
            not isinstance(p.get('top1_label'),str) or
            not isinstance(p.get('top5'),list) or not p.get('top5') or
            not isinstance(p.get('top1_confidence'),(int,float)) or
            not math.isfinite(p['top1_confidence']) or not 0<=p['top1_confidence']<=1):
            raise ProgressMismatchError(f'Malformed/changed journal entry {i}')
    return preds


def save_progress(path:Path, *, identity:dict, predictions:list[dict]) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    try:
        temp.write_text(json.dumps({'status':'INCOMPLETE_INFERENCE_JOURNAL',
                           'identity':identity,'predictions':predictions},indent=2)+'\n',encoding='utf8')
        temp.replace(path)
    finally:
        if temp.is_file():temp.unlink()
