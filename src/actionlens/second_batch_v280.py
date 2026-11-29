"""Second, separately locked acquisition batch. Metadata-only selection; no inference."""
from __future__ import annotations
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import math, shutil, subprocess
from pathlib import Path
from . import batch_acquisition_v250 as acq, expanded_evaluation_v270 as ev
from .foundation import parse_hhmmss
from . import browser_acquisition_v281 as browser
from .training_cohort_v160 import (CohortError, ANNOTATION_REL, OUT_REL, training_catalog,
    load_lock, cohort_rows, read_json, write_once, write_report, canonical_sha, file_digest)

PLAN=Path('datasets/manifests/actionlens_v280_second_batch_lock.json')
REPORT=Path('reports/v280/second_batch_acquisition_status.json')
MIN_END=180.
MIN_ACTIONS=20
PREFERRED_END=900.


def annotation_inventory(root,catalog,excluded):
    """Use only timing and annotation counts; never use verb/noun labels or scores."""
    stats={}
    for row in acq.csv_rows(root/ANNOTATION_REL):
        vid=row['video_id'].strip();pid=row['participant_id'].strip()
        if pid in excluded or catalog['videos'].get(vid)!=pid:continue
        a=parse_hhmmss(row['start_timestamp']);b=parse_hhmmss(row['stop_timestamp'])
        if not (math.isfinite(a) and math.isfinite(b) and 0<=a<b):
            raise CohortError('Invalid annotation interval '+vid)
        s=stats.setdefault(vid,{'participant_id':pid,'video_id':vid,'annotation_count':0,'annotated_end_seconds':0.})
        s['annotation_count']+=1;s['annotated_end_seconds']=max(s['annotated_end_seconds'],b)
    return stats


def select(root,inventory,count):
    """One video per participant, favor substantial coverage and manageable duration.
    Last annotation end is a lower-bound proxy, not a measured media duration.
    Roles are assigned by participant ID, not performance.
    """
    if count not in (3,4,5):raise CohortError('Batch size must be 3, 4 or 5')
    groups=defaultdict(list)
    for s in inventory.values():
        if s['annotated_end_seconds']>=MIN_END and s['annotation_count']>=MIN_ACTIONS:
            groups[s['participant_id']].append(s)
    selected=[];hashes=None
    for pid in sorted(groups):
        options=sorted(groups[pid],key=lambda s:(s['annotated_end_seconds']>PREFERRED_END,-s['annotation_count'],s['annotated_end_seconds'],s['video_id']))
        for s in options:
            try:h,asset=acq.expected_assets(root,[s['video_id']])
            except CohortError as exc:
                # Skip only unavailable assets, not contradictory metadata.
                if str(exc).startswith(('Missing downloader split entry ','Missing/unknown EPIC55 split ','No official MD5 for ')):continue
                raise
            if hashes is not None and h!=hashes:raise CohortError('Downloader metadata changed during selection')
            hashes=h;selected.append({**s,**asset[s['video_id']]});break
        if len(selected)==count:break
    if len(selected)!=count:raise CohortError('Insufficient distinct eligible participants with official checksums; no silent threshold relaxation')
    # For 5: 3 train, 2 development; 4: 2+2; 3: 2+1.
    n_dev=2 if count>=4 else 1
    for i,s in enumerate(selected):s['role']='new_development' if i>=count-n_dev else 'additional_train'
    return hashes,selected


def make_plan(root,count):
    if count not in (3,4,5):raise CohortError('Batch size must be 3, 4 or 5')
    catalog=training_catalog(root);old=load_lock(root);first=acq.checked_plan(root)
    p=read_json(root/ev.PLAN);r=read_json(root/ev.RESULT)
    if (p.get('annotation_sha256')!=catalog['training_metadata_sha256'] or p.get('roles')!=ev.ROLES
        or r.get('status')!='EXPANDED_FIXED_POLICIES_NO_PROMOTION' or r.get('plan_sha256')!=canonical_sha(p)
        or set(r.get('per_video',{}))!=set(ev.ROLES) or r.get('selection_performed') is not False
        or r.get('automatic_promotion') is not False):
        raise CohortError('Complete matching v270 evaluation receipt required')
    excluded={'P01'}|{s['participant_id'] for s in cohort_rows(old)}|{s['participant_id'] for s in first['videos']}
    inventory=annotation_inventory(root,catalog,excluded)
    hashes,videos=select(root,inventory,count)
    if hashes!=first['metadata_sha256']:raise CohortError('Downloader metadata differs from first batch')
    plan={'release':'0.28.0','status':'SECOND_BATCH_FROZEN','count':count,'source_train_sha256':catalog['training_metadata_sha256'],
          'prior_cohort_fingerprint':old['cohort_fingerprint'],'first_batch_fingerprint':first['fingerprint'],
          'evaluation_plan_sha256':file_digest(root/ev.PLAN),'evaluation_receipt_sha256':file_digest(root/ev.RESULT),
          'excluded_participants':sorted(excluded),'selection':{'min_annotated_end_seconds':MIN_END,'min_annotation_count':MIN_ACTIONS,'preferred_end_max_seconds':PREFERRED_END,'basis':'timing and counts only, participant ID order, not action labels or performance'},
          'downloader':acq.repo_identity(root),'metadata_sha256':hashes,'videos':videos,
          'acquisition_only':True,'automatic_promotion':False,'independent_test':False}
    plan['fingerprint']=canonical_sha(plan)
    return plan


def freeze(root,count):
    plan=make_plan(root,count);path=root/PLAN
    if path.exists():
        if read_json(path)!=plan:raise CohortError('Second batch differs from frozen plan; do not overwrite')
    else:
        for row in plan['videos']:
            if (root/OUT_REL/(row['video_id']+'_tsm_windows.json')).exists():raise CohortError('Prior predictions exist: '+row['video_id'])
        write_once(path,plan)
    return plan


def run(root,count=5,mode='acquire',workers=1,browser_folder=None):
    if workers not in (1,2,3):raise CohortError('Workers must be 1, 2 or 3')
    if mode not in ('plan','acquire','audit','browser','import'):raise CohortError('Unknown mode')
    with acq.run_lock(root):
        if mode=='audit' or (mode in ('browser','import') and (root/PLAN).exists()):count=read_json(root/PLAN)['count']
        plan=freeze(root,count)
        if mode=='plan':return plan
        if mode=='browser':return browser.export_links(root,plan)
        if mode=='import' and browser_folder is None:raise CohortError('Browser download folder required')
        ffprobe=shutil.which('ffprobe')
        if not ffprobe:raise CohortError('FFprobe required')
        (root/acq.MEDIA).mkdir(parents=True,exist_ok=True)
        (root/'reports/v250').mkdir(parents=True,exist_ok=True)
        result={'release':'0.28.0','plan_fingerprint':plan['fingerprint'],'status':'IN_PROGRESS','requested':count,'verified':[],'failures':[],'acquisition_only':True,'automatic_promotion':False}
        def process(i,row):
            print(f"V280_BATCH: {i}/{count} {row['video_id']} {row['role']} (annotated end {row['annotated_end_seconds']:.1f}s; {row['annotation_count']} annotations)",flush=True)
            try:
                if mode=='acquire':receipt=acq.acquire_one(root,row,ffprobe)
                elif mode=='import':receipt=browser.import_one(root,row,ffprobe,browser_folder)
                else:receipt=acq.media_receipt(acq.paths(root,row),row,ffprobe)
                duration=receipt['video']['duration_seconds']
                if not math.isfinite(duration) or duration<MIN_END or duration+.25<row['annotated_end_seconds']:
                    raise CohortError('Measured duration inconsistent with locked annotation coverage')
                return 'verified',receipt
            except (OSError,ValueError,RuntimeError,KeyError,TypeError,subprocess.SubprocessError) as exc:
                return 'failures',{'video_id':row['video_id'],'reason':str(exc)[:500]}
        def record(outcome):
            key,value=outcome
            result[key].append(value)
            write_report(root/REPORT,result)
        # The lock remains held for the entire batch. Each downloader writes its
        # own staged file and report; only the coordinator writes batch status.
        if mode=='acquire' and workers>1:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures=[executor.submit(process,i,row) for i,row in enumerate(plan['videos'],1)]
                for future in as_completed(futures):record(future.result())
            order={r['video_id']:i for i,r in enumerate(plan['videos'])}
            for key in ('verified','failures'):result[key].sort(key=lambda r:order[r['video_id']])
        else:
            for i,row in enumerate(plan['videos'],1):record(process(i,row))
        result['status']='ALL_SECOND_BATCH_MEDIA_VERIFIED' if len(result['verified'])==count else 'SECOND_BATCH_INCOMPLETE'
        write_report(root/REPORT,result)
        return result
