"""Passive EPIC TSM checkpoint archive inspection; never imports original code.

No torch.load, pickle.load, extraction or executable code. ZIP consistency is
checked, but this is NOT authenticity verification without a published digest.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import zipfile
from typing import Any

MODEL_SOURCE='https://github.com/epic-kitchens/C1-Action-Recognition-TSN-TRN-TSM.git'
CHECKPOINT_URL='https://www.dropbox.com/s/5yxnzubch7b6niu/tsm_rgb.ckpt?dl=1'


def sha256_path(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def inspect_checkpoint_archive(path:Path, *, max_files:int=20000) -> dict[str,Any]:
    result={'present':path.is_file(),'file':str(path),
            'load_attempted':False,'model_inference_verified':False,
            'authenticity_verified':False,'published_sha256':'unavailable'}
    if not path.is_file():
        result.update({'status':'NOT_DOWNLOADED','next_action':'Run the existing opt-in checkpoint downloader'})
        return result
    size=path.stat().st_size
    result.update({'size_bytes':size,'local_sha256':sha256_path(path)})
    if size<1024*1024:
        result.update({'status':'REJECTED_TOO_SMALL'});return result
    with path.open('rb') as f:header=f.read(4)
    if header.startswith(b'PK\x03\x04'):
        try:
            with zipfile.ZipFile(path,'r') as z:
                names=z.namelist()
                if len(names)>max_files:raise ValueError('Too many archive entries')
                if any(n.startswith(('/', '\\')) or '..' in n.replace('\\','/').split('/') for n in names):
                    raise ValueError('Unsafe member path (no extraction performed)')
                # Archive member checksums require decompression; testzip is bounded by file metadata.
                if sum(i.file_size for i in z.infolist())>20*1024**3:
                    raise ValueError('Implausible archive uncompressed size')
                failed=z.testzip()
                if failed:raise ValueError('ZIP member CRC failure')
                data=[n for n in names if n.endswith('data.pkl')]
                result.update({'archive':'pytorch_zip','entry_count':len(names),
                               'pickle_payload_count':len(data),
                               'status':'ARCHIVE_PLAUSIBLE_NOT_AUTHENTICATED' if data else 'ZIP_NOT_PYTORCH_CHECKPOINT'})
        except (zipfile.BadZipFile,ValueError,RuntimeError,OSError,EOFError) as exc:
            result.update({'status':'REJECTED_CORRUPT_ARCHIVE','reason':str(exc)[:300]})
    elif header[:1]==b'\x80':
        result.update({'archive':'legacy_pickle','status':'LEGACY_PICKLE_NOT_DESERIALIZED',
                       'warning':'Legacy pickle cannot be safely inspected by passive ZIP checks. Do not load in the main venv.'})
    else:
        result.update({'status':'REJECTED_UNRECOGNIZED_FORMAT','header_hex':header.hex()})
    return result


def model_asset_gate(root:Path)->dict[str,Any]:
    src=root/'tools/epic100_official_action_models'
    checkpoint=root/'weights/epic100/tsm_rgb.ckpt'
    src_present=(src/'.git').is_dir()
    if src_present:
        needed=['environment.yml','src/test.py','src/train.py']
        missing=[p for p in needed if not (src/p).is_file()]
    else:missing=['official repository not cloned']
    ck=inspect_checkpoint_archive(checkpoint)
    return {'release':'0.7.0','official_source':MODEL_SOURCE,
            'official_checkpoint_url':CHECKPOINT_URL,
            'official_repo_present':src_present,'official_source_files_missing':missing,
            'checkpoint':ck,
            'safe_to_attempt_automatic_inference':False,
            'status':'SOURCE_AND_CHECKPOINT_PRESENT_NOT_INFERENCE_VERIFIED' if src_present and not missing and ck['status']=='ARCHIVE_PLAUSIBLE_NOT_AUTHENTICATED' else 'NEEDS_MODEL_ASSETS_OR_COMPATIBILITY',
            'next_gate':'Isolated legacy environment and explicit weights-only compatibility test before any neural inference',
            'warning':'Checkpoint local SHA is not an official signature. No untrusted deserialization or EPIC inference performed.'}


def write_gate_report(root:Path,out:Path)->dict[str,Any]:
    info=model_asset_gate(root)
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name(out.name+'.tmp')
    tmp.write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    tmp.replace(out)
    return info
