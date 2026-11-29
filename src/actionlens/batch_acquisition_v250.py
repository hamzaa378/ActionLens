"""Bounded, noninteractive EPIC acquisition. No model inference, label fitting or promotion."""
from __future__ import annotations
import csv, hashlib, os, re, shutil, subprocess, sys, time
from pathlib import Path
from contextlib import contextmanager
from .training_cohort_v160 import (CohortError, training_catalog, load_lock, cohort_rows,
    file_digest, read_json, write_once, write_report, canonical_sha, OUT_REL)
from .video_probe import probe_video

RELEASE='0.25.0'
PLAN=Path('datasets/manifests/actionlens_v250_expansion_lock.json')
REPORT=Path('reports/v250/batch_acquisition_status.json')
PROPOSAL=Path('reports/v200/temporal_context_plan.json')
REPO=Path('tools/epic_downloader')
MEDIA=Path('datasets/epic_kitchens/videos_download')
STAGING=MEDIA/'.actionlens_v250_staging'
META=('epic_55_splits.csv','epic_100_splits.csv','md5.csv')
ORDER=('P07','P08','P11','P09','P12')
GIB=1024**3
RESERVE=10*GIB
START_FREE=15*GIB
ORIGIN='https://github.com/epic-kitchens/epic-kitchens-download-scripts'


def csv_rows(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def repo_identity(root):
    repo=root/REPO
    git=shutil.which('git')
    if not git:raise CohortError('Git unavailable')
    def query(*args):
        p=subprocess.run([git,'-C',str(repo),*args],capture_output=True,text=True,timeout=20)
        if p.returncode:raise CohortError('Downloader Git check failed: '+str(args))
        return p.stdout.strip()
    origin=query('remote','get-url','origin').lower().rstrip('/').removesuffix('.git')
    if origin!=ORIGIN:raise CohortError('Unexpected downloader origin')
    script=repo/'epic_video_downloader_verify.py'
    if not script.is_file():raise CohortError('Verified video downloader required; legacy fallback disabled')
    # Compare checked-in content against the executable, permitting Git CRLF conversion.
    p=subprocess.run([git,'-C',str(repo),'show','HEAD:epic_video_downloader_verify.py'],capture_output=True,timeout=20)
    if p.returncode or p.stdout.replace(b'\r\n',b'\n')!=script.read_bytes().replace(b'\r\n',b'\n'):
        raise CohortError('Downloader script differs from local Git HEAD')
    return {'origin':origin,'commit':query('rev-parse','HEAD'),'script_sha256':file_digest(script)}


def expected_assets(root, vids):
    data=root/REPO/'data'
    hashes={name:file_digest(data/name) for name in META}
    if (data/'errata.csv').is_file():hashes['errata.csv']=file_digest(data/'errata.csv')
    splits={}
    for row in csv_rows(data/META[0]):
        vid=row['video_id'].strip().upper(); split=row['split'].strip()
        if vid in splits and splits[vid]!=split:raise CohortError('Conflicting EPIC55 split '+vid)
        splits[vid]=split
    listed={r['video_id'].strip().upper() for r in csv_rows(data/META[1])}
    errata={r['rdsf_path']:r['dropbox_path'] for r in csv_rows(data/'errata.csv')} if 'errata.csv' in hashes else {}
    md5={}
    for row in csv_rows(data/'md5.csv'):
        key=(row['version'].strip(),row['file_remote_path']);value=row['md5'].strip().lower()
        if key in md5 and md5[key]!=value:raise CohortError('Conflicting official MD5 '+str(key))
        md5[key]=value
    result={}
    for vid in vids:
        pid,suffix=vid.split('_')
        if vid not in listed:raise CohortError('Missing downloader split entry '+vid)
        if len(suffix)==3:version='100';key=f'{pid}/videos/{vid}.MP4'
        else:
            split=splits.get(vid)
            if split not in ('train','test'):raise CohortError('Missing/unknown EPIC55 split '+vid)
            version='55';key=f'videos/{split}/{pid}/{vid}.MP4'
        if key in errata:version='errata'
        digest=md5.get((version,key),'')
        if not re.fullmatch('[0-9a-f]{32}',digest):raise CohortError('No official MD5 for '+vid)
        result[vid]={'expected_md5':digest,'remote_key':key,'source_version':version}
    return hashes,result


def make_plan(root,count=5):
    if count not in (3,4,5):raise CohortError('Batch size must be 3, 4 or 5')
    prior=load_lock(root); catalog=training_catalog(root)
    proposal=read_json(root/PROPOSAL)
    if proposal.get('annotation_sha256')!=catalog['training_metadata_sha256']:
        raise CohortError('Expansion proposal annotation fingerprint mismatch')
    entries=proposal['expansion_proposal'];by_pid={r['participant_id']:r for r in entries}
    if len(by_pid)!=len(entries):raise CohortError('Duplicate expansion participant')
    excluded={r['participant_id'] for r in cohort_rows(prior)}|{'P01'}
    selected=[]
    for pid in ORDER[:count]:
        vid=pid+'_01'; role='new_development' if pid in ('P11','P12') else 'additional_train'
        r=by_pid.get(pid,{})
        if r.get('video_id')!=vid or r.get('proposed_role')!=role or catalog['videos'].get(vid)!=pid or pid in excluded:
            raise CohortError('Unexpected or overlapping expansion entry '+vid)
        selected.append({'participant_id':pid,'video_id':vid,'role':role})
    hashes,assets=expected_assets(root,[r['video_id'] for r in selected])
    plan={'release':RELEASE,'status':'EXPANSION_LOCKED_BEFORE_ACQUISITION','count':count,
          'source_train_sha256':catalog['training_metadata_sha256'],'prior_cohort_fingerprint':prior['cohort_fingerprint'],
          'proposal_sha256':file_digest(root/PROPOSAL),'downloader':repo_identity(root),'metadata_sha256':hashes,
          'videos':[{**r,**assets[r['video_id']]} for r in selected], 'automatic_promotion':False,
          'independent_test':False,'acquisition_only':True}
    plan['fingerprint']=canonical_sha(plan)
    return plan


def freeze(root,count):
    target=root/PLAN
    expected=make_plan(root,count)
    if target.exists():
        if read_json(target)!=expected:raise CohortError('Frozen acquisition batch differs; do not overwrite')
    else:
        for r in expected['videos']:
            if (root/OUT_REL/(r['video_id']+'_tsm_windows.json')).exists():
                raise CohortError('Prior prediction exists for expansion video '+r['video_id'])
        write_once(target,expected)
    return expected


def checked_plan(root):
    plan=read_json(root/PLAN)
    if plan!=make_plan(root,plan['count']):raise CohortError('Frozen expansion evidence changed')
    return plan


def paths(root,row,staged=False):
    base=root/(STAGING if staged else MEDIA)
    target=base/'EPIC-KITCHENS'/row['participant_id']/'videos'/(row['video_id']+'.MP4')
    # Reject links/junction redirections and noncanonical resolved paths.
    if target.resolve()!=target.absolute():raise CohortError('Redirected media path '+str(target))
    partial=Path(str(target)+'.part')
    if staged and partial.resolve()!=partial.absolute():raise CohortError('Redirected partial path '+str(partial))
    return target


def media_receipt(path,row,ffprobe):
    if not path.is_file() or path.is_symlink() or path.stat().st_size<=0:
        raise CohortError('Media missing or invalid: '+str(path))
    md5=hashlib.md5();sha=hashlib.sha256();size=0
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            md5.update(chunk);sha.update(chunk);size+=len(chunk)
    if md5.hexdigest()!=row['expected_md5'] or size!=path.stat().st_size:raise CohortError('Media MD5/size mismatch: '+str(path))
    probe=probe_video(path,ffprobe)
    if probe.get('probe_status')!='PROBED_UNVERIFIED' or not probe.get('width') or not probe.get('height'):
        raise CohortError('FFprobe did not find valid video: '+str(path))
    return {'video_id':row['video_id'],'role':row['role'],'status':'MD5_AND_FFPROBE_VERIFIED',
            'bytes':size,'md5':md5.hexdigest(),'sha256':sha.hexdigest(),'video':probe}


def command(root,row):
    return [sys.executable,str(root/REPO/'epic_video_downloader_verify.py'),
            '--specific-videos',row['video_id'],'--output-path',str(root/STAGING),
            '--max-retries','3','--verify-ssl','--report',str(root/'reports/v250'/('download_'+row['video_id']+'.csv'))]


def free_bytes(root):return shutil.disk_usage(root/MEDIA).free


def download_one(root,row):
    if free_bytes(root)<START_FREE:raise CohortError('Less than 15 GiB free before download; free space and rerun')
    # Run one bounded item at a time. Polling is best-effort, not a filesystem quota.
    p=subprocess.Popen(command(root,row),cwd=root/REPO,stdin=subprocess.DEVNULL)
    try:
        while p.poll() is None:
            if free_bytes(root)<RESERVE:raise CohortError('Disk reserve breached; stopping downloader, partial file retained')
            time.sleep(1)
        if p.returncode:raise CohortError('Downloader exit '+str(p.returncode))
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()


def promote(staged,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise CohortError('Existing destination protected: '+str(target))
    if os.name=='nt':os.rename(staged,target) # Windows rename refuses existing target.
    else:os.link(staged,target);staged.unlink()


@contextmanager
def run_lock(root):
    lock=root/'_state/v250_acquisition.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    try: f=lock.open('x',encoding='utf-8')
    except FileExistsError:raise CohortError('Acquisition lock exists. Ensure no run is active before removing stale lock.')
    try:
        with f:f.write(str(os.getpid())+'\n')
        yield
    finally:lock.unlink(missing_ok=True)


def acquire_one(root,row,ffprobe):
    final=paths(root,row); staged=paths(root,row,True)
    if final.exists():return media_receipt(final,row,ffprobe)
    if staged.exists():
        try:receipt=media_receipt(staged,row,ffprobe)
        except CohortError:receipt=None
    else:receipt=None
    if receipt is None:
        # Only staged data is eligible for downloader replacement/resume.
        download_one(root,row);receipt=media_receipt(staged,row,ffprobe)
    promote(staged,final)
    return receipt


def run(root,count=5,download=True):
    with run_lock(root):
        plan=freeze(root,count) if download else checked_plan(root)
        ffprobe=shutil.which('ffprobe')
        if not ffprobe:raise CohortError('FFprobe required for acquisition/audit')
        (root/MEDIA).mkdir(parents=True,exist_ok=True)
        (root/'reports/v250').mkdir(parents=True,exist_ok=True)
        result={'release':RELEASE,'plan_fingerprint':plan['fingerprint'],'status':'IN_PROGRESS',
                'requested':plan['count'],'verified':[],'failures':[], 'acquisition_only':True,'automatic_promotion':False}
        for i,row in enumerate(plan['videos'],1):
            print(f"V250_BATCH: {i}/{plan['count']} {row['video_id']} {row['role']}",flush=True)
            try:
                receipt=acquire_one(root,row,ffprobe) if download else media_receipt(paths(root,row),row,ffprobe)
                result['verified'].append(receipt)
            except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
                result['failures'].append({'video_id':row['video_id'],'reason':str(e)[:500]})
            write_report(root/REPORT,result)
        result['status']='ALL_BATCH_MEDIA_VERIFIED' if len(result['verified'])==plan['count'] else 'BATCH_INCOMPLETE'
        write_report(root/REPORT,result)
        return result
