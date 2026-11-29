"""v0.9.0 read-only model/source verification and protected pilot-result snapshot.

Runs BEFORE full-window inference; never alters model weights or source video.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.epic_tsm_v080 import sha256_file,write_json_atomic
from actionlens.epic_selection_v090 import MODEL_NAME
from actionlens.video_probe import probe_video

PIN_SHA='b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c'
PIN_COMMIT='e8e1a791944305c33adef09a966c51c0dfef0d38'


def preflight(root:Path, *, snapshot:bool=True) -> dict:
    video=root/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS/P01/videos/P01_11.MP4'
    checkpoint=root/'weights/epic100/tsm_rgb.ckpt'
    source=root/'tools/epic100_official_action_models'
    if not video.is_file() or not checkpoint.is_file():
        raise FileNotFoundError('Original EPIC video and TSM checkpoint must already exist')
    if sha256_file(checkpoint)!=PIN_SHA:
        raise ValueError('TSM checkpoint differs from Windows-verified v0.8.4 file')
    commit=subprocess.run(['git','-C',str(source),'rev-parse','HEAD'],
                          text=True,capture_output=True,timeout=15,check=True).stdout.strip()
    if commit!=PIN_COMMIT:raise ValueError('EPIC model source commit differs from previously verified checkout')
    if not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
        raise ValueError('Need FFmpeg and FFprobe on PATH')
    media=probe_video(video,shutil.which('ffprobe'))
    if media.get('probe_status')!='PROBED_UNVERIFIED':raise ValueError('Video probe failed')
    if not 2*60<=float(media['duration_seconds'])<=10*60:
        raise ValueError('Unexpected duration for EPIC full-video pilot')
    srcdir=root/'outputs/v080_epic_tsm'
    previous=srcdir/'P01_11_tsm_windows.json'
    files=[]
    if previous.is_file():
        old=json.loads(previous.read_text(encoding='utf8'))
        if old.get('status')!='MODEL_INFERENCE_COMPLETED_EPIC_LABELS' or old.get('model',{}).get('model_name')!=MODEL_NAME:
            raise ValueError('Existing previous report has unexpected provenance; preserve it manually')
        for leaf in ('P01_11_tsm_windows.json','P01_11_tsm_detections.jsonl',
                     'P01_11_tsm_detections.jsonl.provenance.json'):
            p=srcdir/leaf
            if p.is_file():files.append(p)
    backup=None
    if snapshot and files and old['model'].get('full_video_processed') is not True:
        backup=root/'outputs/v090_epic_highlights/preserved_v084_eight_window_pilot'
        backup.mkdir(parents=True,exist_ok=True)
        for src in files:
            dest=backup/src.name
            if dest.is_file():
                if sha256_file(dest)!=sha256_file(src):
                    raise ValueError('Existing pilot backup differs; refusing to replace it')
            else:shutil.copy2(src,dest)
        write_json_atomic(backup/'backup_manifest.json',{
            'status':'PILOT_BACKUP_PRESERVED','checkpoint_sha256':PIN_SHA,
            'files':{p.name:sha256_file(p) for p in files},
            'note':'A full-model inference run will replace files in outputs/v080_epic_tsm only.'})
    return {'status':'READY_FOR_FULL_EPIC_TSM_INFERENCE','video':str(video),
            'video_duration_seconds':media['duration_seconds'],
            'checkpoint_sha256':PIN_SHA,'official_source_commit':PIN_COMMIT,
            'pilot_backup':str(backup) if backup else None,
            'previous_pilot_window_count':len(old.get('raw_windows',[])) if files else None,
            'warning':'This preflight does not execute model inference or verify generalization.'}


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument('--no-snapshot',action='store_true')
    args=ap.parse_args()
    try:
        r=preflight(ROOT,snapshot=not args.no_snapshot)
        target=ROOT/'reports/v090/full_model_preflight.json'
        write_json_atomic(target,r)
    except (OSError,ValueError,KeyError,TypeError,subprocess.CalledProcessError) as exc:
        print('V090_FULL_MODEL_PREFLIGHT: BLOCKED',str(exc),file=sys.stderr)
        return 2
    print('V090_FULL_MODEL_PREFLIGHT: PASS')
    print('PREVIOUS_PILOT_WINDOWS:',r['previous_pilot_window_count'])
    print('BACKUP:',r['pilot_backup'])
    print('REPORT:',target)
    return 0
if __name__=='__main__':raise SystemExit(main())
