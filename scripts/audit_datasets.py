"""No-network inventory: explicit missing/present evidence, no fabricated success."""
from __future__ import annotations
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[1]


def git_commit(path:Path):
    if not (path/'.git').exists():return None
    try:
        out=subprocess.run(['git','-C',str(path),'rev-parse','HEAD'],capture_output=True,text=True,timeout=12)
        return out.stdout.strip() if out.returncode==0 else None
    except (OSError,subprocess.TimeoutExpired):return None


def nonempty_files(folder:Path,exts):
    if not folder.exists():return []
    return [p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in exts and p.stat().st_size>0]


def audit(root:Path,strict:bool=False):
    sources={
      'epic_annotations':root/'datasets/epic_kitchens/annotations_source',
      'epic_downloader':root/'tools/epic_downloader',
      'fpvsum':root/'datasets/fpvsum/source',
    }
    checks={}
    for name,p in sources.items():
        checks[name]={'status':'PRESENT' if (p/'.git').exists() else 'MISSING', 'git_commit':git_commit(p)}
    epic_validation=sources['epic_annotations']/'EPIC_100_validation.csv'
    checks['epic_validation_annotations']={'status':'PRESENT' if epic_validation.is_file() and epic_validation.stat().st_size>0 else 'MISSING',
                                            'path':str(epic_validation)}
    pilot=root/'datasets/manifests/epic_validation_pilot.csv'
    pilot_rows=[]
    if pilot.is_file():
        try:
            with pilot.open(newline='',encoding='utf-8') as fh:pilot_rows=list(csv.DictReader(fh))
            checks['pilot_manifest']={'status':'PRESENT','count':len(pilot_rows)}
        except (OSError,csv.Error) as exc:
            checks['pilot_manifest']={'status':'INVALID','error':str(exc)}
    else:
        checks['pilot_manifest']={'status':'MISSING'}
    epic_videos=nonempty_files(root/'datasets/epic_kitchens/videos_download',{'.mp4','.mov'})
    fpv_videos=nonempty_files(root/'datasets/fpvsum/videos',{'.mp4','.mov','.mkv'})
    checks['epic_video_files']={'status':'PRESENT_UNCHECKED' if epic_videos else 'MISSING','count':len(epic_videos),
       'note':'Presence does not prove an original or valid MP4 or its checksum.'}
    checks['fpvsum_video_files']={'status':'PRESENT_UNCHECKED' if fpv_videos else 'MISSING','count':len(fpv_videos)}
    fpv_annot=nonempty_files(sources['fpvsum']/'annotation',{'.mat','.csv','.json','.h5','.txt'})
    checks['fpvsum_annotation_files']={'status':'PRESENT_UNPARSED' if fpv_annot else 'MISSING', 'count':len(fpv_annot)}
    checks['epic_pilot_video_status']={'present_according_to_last_manifest':sum(row.get('video_status')=='PRESENT_UNCHECKED' for row in pilot_rows),
      'pilot_total':len(pilot_rows), 'note':'Re-run manifest after obtaining videos to refresh statuses.'}
    checks['tools']={'git_on_path':bool(shutil.which('git')),'ffmpeg_on_path':bool(shutil.which('ffmpeg')),
       'ffprobe_on_path':bool(shutil.which('ffprobe'))}
    overall='METADATA_READY' if all(checks[x]['status']=='PRESENT' for x in ('epic_annotations','epic_downloader','fpvsum','epic_validation_annotations')) else 'METADATA_INCOMPLETE'
    report={'release':'0.3.0','generated_at_utc':datetime.now(timezone.utc).isoformat(), 'overall_status':overall,
      'media_downloaded_by_this_audit':False,'checks':checks}
    out=root/'reports'
    out.mkdir(parents=True,exist_ok=True)
    (out/'dataset_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    lines=[f'ActionLens v0.3.0 dataset audit: {overall}']
    lines.extend(f'- {key}: {value.get("status", str(value))}' for key,value in checks.items())
    lines.extend(['',f'JSON: {out/"dataset_audit.json"}', 'No video integrity or action-model accuracy claim is made.'])
    (out/'dataset_audit.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
    return 2 if strict and overall!='METADATA_READY' else 0

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--require-metadata',action='store_true')
    a=p.parse_args()
    sys.exit(audit(a.root.resolve(),a.require_metadata))
