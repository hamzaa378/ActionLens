"""V0.16 EPIC training-only cohort and batch prediction preparation.

The choice of videos is based exclusively on official EPIC_100_train video IDs,
participant IDs and local file presence, never action labels or performance.
A cohort must be explicitly locked before inference. Nothing here retrains TSM.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .trainable_reranker_v150 import (PROTOCOL, MIN_DEV_PARTICIPANTS,
                                      MIN_TRAIN_PARTICIPANTS, validate_protocol,
                                      validate_report)

class CohortError(ValueError):
    pass

VIDEO_RE = re.compile(r'^(P\d{2})_(\d{2,3})$')
CHECKPOINT_REL = Path('weights/epic100/tsm_rgb.ckpt')
ANNOTATION_REL = Path('datasets/epic_kitchens/annotations_source/EPIC_100_train.csv')
DRAFT_REL = Path('reports/v160/training_cohort_draft.json')
LOCK_REL = Path('datasets/manifests/actionlens_v160_cohort_lock.json')
PROTOCOL_REL = Path('datasets/manifests/actionlens_v150_locked_protocol.json')
OUT_REL = Path('outputs/v080_epic_tsm')
OFFICIAL_REPO = 'https://github.com/epic-kitchens/C1-Action-Recognition-TSN-TRN-TSM'
PINNED_MODEL_COMMIT = 'e8e1a791944305c33adef09a966c51c0dfef0d38'
EXPECTED_PREPROCESS = {'frames':8,'center_crop':224,'short_side':256,
                       'mean':[.485,.456,.406],'std':[.485,.456,.406]}


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for part in iter(lambda: handle.read(2 ** 20), b''):
            h.update(part)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj, dict):
        raise CohortError('Expected JSON object: ' + str(path))
    return obj


def canonical_sha(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def write_once(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as dest:
        json.dump(data, dest, indent=2, ensure_ascii=False, sort_keys=True)
        dest.write('\n')


def write_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True)+'\n', encoding='utf-8')
    temp.replace(path)


def participant(video_id: str) -> str:
    match = VIDEO_RE.fullmatch(video_id)
    if not match:
        raise CohortError('Invalid EPIC video identifier: ' + repr(video_id))
    return match.group(1)


def training_catalog(root: Path) -> dict:
    """Read *only* participant/video metadata from official train CSV.

    The CSV contains GT columns, which this loader deliberately never reads.
    """
    path = root / ANNOTATION_REL
    if not path.is_file():
        raise CohortError('Official EPIC_100_train.csv missing at ' + str(path) +
                          '. Run RUN_02_ACQUIRE_METADATA_FRESH_WINDOWS_CMD.cmd first.')
    by_video: dict[str, str] = {}
    with path.open('r', newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {'video_id', 'participant_id'} <= set(reader.fieldnames):
            raise CohortError('EPIC train annotations must have video_id and participant_id columns')
        for row in reader:
            vid = (row.get('video_id') or '').strip()
            pid = (row.get('participant_id') or '').strip()
            parsed = participant(vid)
            if pid != parsed:
                raise CohortError('Participant ID conflict in official training CSV: '+vid)
            if vid in by_video and by_video[vid] != pid:
                raise CohortError('Inconsistent participant mapping: '+vid)
            by_video[vid] = pid
    if not by_video:
        raise CohortError('EPIC training annotations contain no video IDs')
    # Exclude all P01 footage: P01_11 is repeatedly inspected; apply stronger group guard.
    by_video = {v:p for v,p in by_video.items() if p != 'P01'}
    if not by_video:
        raise CohortError('No train-split videos outside P01')
    validation = root/'datasets/epic_kitchens/annotations_source/EPIC_100_validation.csv'
    if validation.is_file():
        with validation.open('r', newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames and 'video_id' in reader.fieldnames:
                val_ids = {r['video_id'].strip() for r in reader if r.get('video_id')}
                overlap = val_ids.intersection(by_video)
                if overlap:
                    raise CohortError('Training CSV overlaps validation video IDs: '+','.join(sorted(overlap)[:5]))
    return {'videos':by_video, 'participants':sorted(set(by_video.values())),
            'training_metadata_sha256':file_digest(path), 'source_path':str(path),
            'source_split':'EPIC_100_train.csv', 'P01_excluded':True}


def local_media(root: Path, video_id: str) -> Path | None:
    pid=participant(video_id)
    parent = root/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS'/pid/'videos'
    for suffix in ('.MP4','.mp4'):
        path=parent/(video_id+suffix)
        if path.is_file() and not path.is_symlink() and path.stat().st_size>0:
            return path
    return None


def draft_cohort(root: Path) -> dict:
    catalog=training_catalog(root)
    groups:dict[str,list[str]]=defaultdict(list)
    for vid,pid in catalog['videos'].items(): groups[pid].append(vid)
    if len(groups)<MIN_TRAIN_PARTICIPANTS+MIN_DEV_PARTICIPANTS:
        raise CohortError('Need 5 distinct non-P01 participants in EPIC_100_train.csv')
    chosen=[]
    # Prefer participants with local media, avoiding unnecessary multi-GB downloads.
    participants=sorted(groups,key=lambda pid:(not any(local_media(root,v) is not None for v in groups[pid]),pid))
    for pid in participants:
        vids=sorted(groups[pid], key=lambda vid:(local_media(root,vid) is None,vid))
        chosen.append({'video_id':vids[0], 'participant_id':pid,
                       'media_present_at_draft':local_media(root,vids[0]) is not None})
        if len(chosen)==MIN_TRAIN_PARTICIPANTS+MIN_DEV_PARTICIPANTS:break
    weights=root/CHECKPOINT_REL
    if not weights.is_file():raise CohortError('Missing pinned TSM checkpoint at '+str(weights))
    plan={'release':'0.16.0','status':'DRAFT_ONLY_NO_MODEL_TRAINING',
          'source_train_sha256':catalog['training_metadata_sha256'],
          'checkpoint_sha256':file_digest(weights), 'source_split':'EPIC_100_train.csv',
          'selection_basis':'participant and video IDs; local media presence; not action labels',
          'training_participant_count':MIN_TRAIN_PARTICIPANTS,
          'development_participant_count':MIN_DEV_PARTICIPANTS,
          'train':chosen[:MIN_TRAIN_PARTICIPANTS],
          'development':chosen[MIN_TRAIN_PARTICIPANTS:],
          'no_p01_validation_used':True,'requires_explicit_lock_before_inference':True,
          'note':'You may edit train/development video IDs before locking, but they must exist in official train split.'}
    write_report(root/DRAFT_REL,plan)
    return plan


def _cohort_groups(catalog:dict, data:dict) -> list[dict]:
    rows=[]; seen=set(); groups={}
    for key,count in (('train',MIN_TRAIN_PARTICIPANTS),('development',MIN_DEV_PARTICIPANTS)):
        group=data.get(key)
        if not isinstance(group,list) or len(group)!=count:
            raise CohortError(key+' requires exactly '+str(count)+' videos from distinct participants')
        pids=set()
        for obj in group:
            if not isinstance(obj,dict):raise CohortError('Invalid cohort record')
            vid=obj.get('video_id');pid=obj.get('participant_id')
            if not isinstance(vid,str):raise CohortError('Video ID must be text')
            if participant(vid)!=pid or catalog['videos'].get(vid)!=pid:
                raise CohortError('Video not in official EPIC_100_train: '+str(vid))
            if vid in seen or pid in pids:
                raise CohortError('Duplicate video or participant in cohort')
            seen.add(vid);pids.add(pid)
            rows.append({'video_id':vid,'participant_id':pid,'role':key})
        groups[key]=pids
    if groups['train'] & groups['development']:
        raise CohortError('Participant leakage across train and development')
    return rows


def lock_cohort(root: Path) -> dict:
    target=root/LOCK_REL
    if target.exists():raise CohortError('Cohort already locked; never overwrite or silently reselect')
    draft=read_json(root/DRAFT_REL)
    catalog=training_catalog(root)
    ckpt=root/CHECKPOINT_REL
    if (draft.get('source_split')!='EPIC_100_train.csv' or
            draft.get('source_train_sha256')!=catalog['training_metadata_sha256'] or
            not ckpt.is_file() or draft.get('checkpoint_sha256')!=file_digest(ckpt)):
        raise CohortError('Draft metadata or checkpoint identity changed; regenerate and inspect draft')
    rows=_cohort_groups(catalog,draft)
    # No candidate may already have a prediction file; lock the cohort prior to evaluation.
    existing=[r['video_id'] for r in rows if (root/OUT_REL/(r['video_id']+'_tsm_windows.json')).exists()]
    if existing:raise CohortError('Lock before viewing predictions for selected videos: '+','.join(existing))
    lock={'release':'0.16.0','status':'COHORT_LOCKED_BEFORE_INFERENCE',
          'source_split':'EPIC_100_train.csv',
          'source_train_sha256':catalog['training_metadata_sha256'],
          'checkpoint_sha256':draft['checkpoint_sha256'],
          'train':[{'video_id':r['video_id'],'participant_id':r['participant_id']} for r in rows if r['role']=='train'],
          'development':[{'video_id':r['video_id'],'participant_id':r['participant_id']} for r in rows if r['role']=='development'],
          'automatic_promotion':False,'forbid_P01':True,
          'locked_utc':datetime.now(timezone.utc).isoformat(),
          'note':'Cohort chosen without reading action labels or prediction quality; not held-out official EPIC evaluation.'}
    lock['cohort_fingerprint']=canonical_sha({k:lock[k] for k in ('source_train_sha256','checkpoint_sha256','train','development')})
    write_once(target,lock)
    return lock


def load_lock(root:Path) -> dict:
    data=read_json(root/LOCK_REL)
    catalog=training_catalog(root)
    ckpt=root/CHECKPOINT_REL
    if (data.get('status')!='COHORT_LOCKED_BEFORE_INFERENCE' or
            data.get('source_train_sha256')!=catalog['training_metadata_sha256'] or
            not ckpt.is_file() or data.get('checkpoint_sha256')!=file_digest(ckpt)):
        raise CohortError('Locked training metadata or checkpoint has changed')
    rows=_cohort_groups(catalog,data)
    expected=canonical_sha({k:data[k] for k in ('source_train_sha256','checkpoint_sha256','train','development')})
    if data.get('cohort_fingerprint')!=expected:
        raise CohortError('Frozen cohort fingerprint mismatch')
    return data


def cohort_rows(lock:dict)->list[dict]:
    return [{**row,'role':role} for role in ('train','development') for row in lock[role]]


def audit_cohort(root:Path)->dict:
    lock=load_lock(root)
    complete=[];missing_media=[];missing_predictions=[];rejected=[]
    from .epic_tsm_v080 import sha256_file
    for item in cohort_rows(lock):
        vid=item['video_id'];media=local_media(root,vid)
        if media is None:missing_media.append(vid)
        path=root/OUT_REL/(vid+'_tsm_windows.json')
        if not path.is_file():
            missing_predictions.append(vid)
            continue
        try:
            report=read_json(path)
            validate_report(report,vid,lock['checkpoint_sha256'])
            if report['model'].get('model_name')!='OFFICIAL_EPIC100_TSM_RGB_STRICT_WEIGHTS_ONLY':
                raise CohortError('Non-official EPIC TSM report')
            if report['model'].get('full_video_processed') is not True:
                raise CohortError('Incomplete video')
            src=report['model'].get('source')
            if (not isinstance(src,dict) or src.get('remote','').rstrip('/').removesuffix('.git')!=OFFICIAL_REPO or
                    src.get('commit')!=PINNED_MODEL_COMMIT):
                raise CohortError('Official TSM source commit/remote mismatch')
            if report['model'].get('preprocessing')!=EXPECTED_PREPROCESS:
                raise CohortError('Official eight-frame TSM preprocessing mismatch')
            if float(report['model'].get('window_seconds',0))!=4. or float(report['model'].get('stride_seconds',0))!=2.:
                raise CohortError('Unsupported training video temporal sampling')
            complete.append({**item,'prediction_sha256':sha256_file(path),
                             'windows':len(report['raw_windows'])})
        except (ValueError,TypeError,KeyError,OSError) as exc:
            rejected.append({'video_id':vid,'reason':str(exc)[:280]})
    status=('READY_TO_FREEZE_V150_PROTOCOL' if len(complete)==5 and not rejected else
            'BLOCKED_PREDICTION_INTEGRITY' if rejected else 'AWAITING_BATCH_PREDICTIONS')
    return {'release':'0.16.0','status':status,'cohort_fingerprint':lock['cohort_fingerprint'],
            'training_video_count':len(lock['train']),
            'development_video_count':len(lock['development']),
            'complete_predictions':complete,'missing_media':missing_media,
            'missing_predictions':missing_predictions,'rejected_predictions':rejected,
            'no_retraining_performed':True,'no_validation_labels_accessed':True,
            'official_benchmark_ready':False}


def freeze_v150_protocol(root: Path) -> dict:
    outcome=audit_cohort(root)
    if outcome['status']!='READY_TO_FREEZE_V150_PROTOCOL':
        raise CohortError('Five complete, verified train-only predictions required before protocol freeze')
    lock=load_lock(root)
    by_vid={r['video_id']:r for r in outcome['complete_predictions']}
    doc={'protocol':PROTOCOL,'annotations':'EPIC_100_train.csv',
         'checkpoint_sha256':lock['checkpoint_sha256'],
         'frozen_before_annotations':True,'automatic_promotion':False,
         'train':[{k:by_vid[r['video_id']][k] for k in ('video_id','participant_id','prediction_sha256')} for r in lock['train']],
         'development':[{k:by_vid[r['video_id']][k] for k in ('video_id','participant_id','prediction_sha256')} for r in lock['development']]}
    validate_protocol(doc)
    target=root/PROTOCOL_REL
    if target.exists():
        if read_json(target)!=doc:raise CohortError('Existing locked v0.15 protocol differs; refusing overwrite')
        return doc
    write_once(target,doc)
    return doc
