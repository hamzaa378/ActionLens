"""EPIC RGB TSM official source and checkpoint readiness: never deserialize ckpt.

Official source is NC-licensed and older (legacy dependencies), so this does
not import it into ActionLens' working Python 3.12 venv automatically.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SOURCE_URL='https://github.com/epic-kitchens/C1-Action-Recognition-TSN-TRN-TSM.git'
CKPT_URL='https://www.dropbox.com/s/5yxnzubch7b6niu/tsm_rgb.ckpt?dl=1'
MIN_CKPT_SIZE=1024*1024


def hash_file(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def inspect_checkpoint(path:Path)->dict:
    if not path.is_file():return {'present':False,'file':str(path)}
    size=path.stat().st_size
    with path.open('rb') as f:head=f.read(16)
    signature='pytorch_zip' if head.startswith(b'PK\x03\x04') else 'possible_pickle' if head[:1]==b'\x80' else 'unknown'
    return {'present':True,'file':str(path),'size_bytes':size,
            'signature':signature,'plausible_checkpoint':size>=MIN_CKPT_SIZE and signature!='unknown',
            'local_sha256':hash_file(path),
            'not_deserialized':True,'warning':'SHA-256 is a local download fingerprint; official published digest is not supplied.'}


def clone_source(root:Path)->dict:
    destination=root/'tools'/'epic100_official_action_models'
    if destination.exists():
        if not (destination/'.git').is_dir():
            raise RuntimeError(f'Existing directory is not a git repository: {destination}; refusing overwrite')
        existing=subprocess.run(['git','-C',str(destination),'remote','get-url','origin'],capture_output=True,text=True,timeout=30)
        if existing.returncode or existing.stdout.strip().rstrip('/') not in (SOURCE_URL,SOURCE_URL.removesuffix('.git')):
            raise RuntimeError('Git origin does not match official repository; refusing update')
        action='reused_without_pull'
    else:
        if not shutil.which('git'):raise RuntimeError('Git missing')
        destination.parent.mkdir(parents=True,exist_ok=True)
        result=subprocess.run(['git','clone','--depth','1',SOURCE_URL,str(destination)],capture_output=True,text=True,timeout=600)
        if result.returncode:raise RuntimeError('Git clone failed: '+result.stderr[-800:])
        action='cloned'
    rev=subprocess.run(['git','-C',str(destination),'rev-parse','HEAD'],capture_output=True,text=True,timeout=30)
    if rev.returncode:raise RuntimeError('Git revision failed')
    return {'status':action,'path':str(destination),'commit':rev.stdout.strip(),
            'official_source':SOURCE_URL,'license':'CC BY-NC 4.0 (review before redistribution/commercial usage)'}


def main()->int:
    ap=argparse.ArgumentParser(description='Inspect official EPIC RGB TSM source/checkpoint WITHOUT deserializing weights')
    ap.add_argument('--clone-source',action='store_true')
    ap.add_argument('--checkpoint',type=Path,default=ROOT/'weights/epic100/tsm_rgb.ckpt')
    ap.add_argument('--report',type=Path,default=ROOT/'reports/v060/epic_model_source_status.json')
    a=ap.parse_args()
    try:
        root=ROOT
        src=root/'tools'/'epic100_official_action_models'
        source_status=clone_source(root) if a.clone_source else {'status':'present_unverified' if (src/'.git').is_dir() else 'not_cloned',
                                                                'path':str(src),'official_source':SOURCE_URL}
        checkpoint=inspect_checkpoint(a.checkpoint)
        output={'release':'0.6.0','source':source_status,'checkpoint':checkpoint,
                'official_checkpoint_url':CKPT_URL,'model_architecture':'TSM_RGB_EPIC100',
                'inference_ready':False,
                'reason':'Checkpoint presence does not establish compatibility with modern PyTorch or working inference. A tested adapter is still required.',
                'warning':'NO model checkpoint deserialization, EPIC GPU inference, or EPIC validation accuracy is claimed.'}
        a.report.parent.mkdir(parents=True,exist_ok=True)
        tmp=a.report.with_name(a.report.name+'.tmp')
        tmp.write_text(json.dumps(output,indent=2)+'\n',encoding='utf8');tmp.replace(a.report)
        print('V060_EPIC_MODEL_SOURCE: INSPECTED_ONLY')
        print('SOURCE:',source_status['status'])
        print('CHECKPOINT:',checkpoint.get('present'),'PLAUSIBLE:',checkpoint.get('plausible_checkpoint',False))
        print('REPORT:',a.report)
        return 0
    except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
        print('V060_EPIC_MODEL_SOURCE: BLOCKED',str(exc),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
