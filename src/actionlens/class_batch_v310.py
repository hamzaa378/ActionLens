"""Third batch: deterministic training-only class-coverage acquisition, no fitting."""
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import math, re, shutil, subprocess, html
from . import batch_acquisition_v250 as acq, browser_acquisition_v281 as browser
from . import second_batch_v280 as second, second_cache_v290 as cache, second_evaluation_v300 as ev
from .training_cohort_v160 import (CohortError, read_json, write_once, write_report, file_digest,
    canonical_sha, training_catalog, ANNOTATION_REL, OUT_REL)
from .foundation import parse_hhmmss
PLAN=Path('datasets/manifests/actionlens_v310_class_batch_lock.json')
REPORT=Path('reports/v310/class_batch_acquisition.json')
LINKS=Path('reports/v310/browser_download_links.html')
KINDS=('verb_counts','noun_counts','pair_counts')
# Marginal gains capped at 5 examples/class. Integer scores avoid floating ties.
WEIGHTS=(4,4,2)
MIN_END=180.; MIN_ACTIONS=20; PREFERRED_END=900.

def inventory(root,catalog,excluded):
    out={}
    for row in acq.csv_rows(root/ANNOTATION_REL):
        vid=row['video_id'].strip(); pid=row['participant_id'].strip()
        if pid in excluded or catalog['videos'].get(vid)!=pid:continue
        if not re.fullmatch(r'P\d{2,3}_\d{2,3}',vid) or vid.split('_')[0]!=pid:raise CohortError('Invalid candidate identity')
        a,b=map(parse_hhmmss,(row['start_timestamp'],row['stop_timestamp']))
        v,n=int(row['verb_class']),int(row['noun_class'])
        if not (math.isfinite(a) and math.isfinite(b) and 0<=a<b and 0<=v<97 and 0<=n<300):raise CohortError('Invalid candidate annotation '+vid)
        s=out.setdefault(vid,{'video_id':vid,'participant_id':pid,'annotation_count':0,'annotated_end_seconds':0.,**{k:Counter() for k in KINDS}})
        s['annotation_count']+=1;s['annotated_end_seconds']=max(s['annotated_end_seconds'],b)
        for k,label in zip(KINDS,(str(v),str(n),f'{v}:{n}')):s[k][label]+=1
    return out

def gain(s,counts):
    return sum(w*sum(min(n,max(0,5-counts[k].get(c,0))) for c,n in s[k].items()) for k,w in zip(KINDS,WEIGHTS))

def select(root,inv,cov,count,metadata):
    if count not in (3,4,5):raise CohortError('Batch size must be 3, 4 or 5')
    counts={k:Counter(cov[k]) for k in KINDS}; options=[s for s in inv.values() if s['annotation_count']>=MIN_ACTIONS and s['annotated_end_seconds']>=MIN_END]
    selected=[]; unavailable=[]
    while len(selected)<count and options:
        # Prefer manageable-duration videos; within each tier maximize deficit reduction.
        options.sort(key=lambda s:(s['annotated_end_seconds']>PREFERRED_END,-gain(s,counts),-s['annotation_count'],s['annotated_end_seconds'],s['video_id']))
        s=options.pop(0);vid=s['video_id']
        try: hashes,assets=acq.expected_assets(root,[vid])
        except CohortError as exc:
            if str(exc).startswith(('Missing downloader split entry ','Missing/unknown EPIC55 split ','No official MD5 for ')):
                unavailable.append(vid);continue
            raise
        if hashes!=metadata:raise CohortError('Downloader metadata changed')
        record={k:s[k] for k in ('video_id','participant_id','annotation_count','annotated_end_seconds')}
        record.update(assets[vid]);record['role']='additional_train';record['weighted_deficit_gain']=gain(s,counts)
        record['new_classes']={k:sum(c not in counts[k] for c in s[k]) for k in KINDS}
        for k in KINDS:counts[k].update(s[k])
        selected.append(record); options=[t for t in options if t['participant_id']!=s['participant_id']]
    if len(selected)!=count:raise CohortError('Insufficient eligible unused participants with checksums; no silent relaxation')
    projected={k:{'represented':len(counts[k]),'singleton':sum(n==1 for n in counts[k].values()),'under_five':sum(n<5 for n in counts[k].values())} for k in KINDS}
    return selected,projected,unavailable

def make_plan(root,count):
    p=read_json(root/second.PLAN); p=second.freeze(root,p['count']);roles=cache.roles_for(root,p)
    catalog=training_catalog(root);cov=cache.coverage(root,roles)
    prior=read_json(root/ev.PLAN);r=read_json(root/ev.RESULT)
    if (r.get('status')!='SECOND_FIXED_POLICIES_NO_PROMOTION' or r.get('plan_sha256')!=canonical_sha(prior) or prior.get('roles')!=ev.ROLES or set(r.get('per_video',{}))!=set(ev.ROLES) or r.get('selection_performed') is not False or r.get('automatic_promotion') is not False or prior.get('annotation_sha256')!=catalog['training_metadata_sha256'] or prior.get('train_coverage_sha256')!=canonical_sha(cov) or read_json(root/cache.COVERAGE)!=cov):raise CohortError('Matching v300 evaluation and training coverage required')
    excluded={'P01'}|{v.split('_')[0] for v in roles}
    inv=inventory(root,catalog,excluded);videos,projected,unavailable=select(root,inv,cov,count,p['metadata_sha256'])
    plan={'release':'0.31.0','status':'CLASS_BATCH_FROZEN','count':count,'videos':videos,'excluded_participants':sorted(excluded),'source_train_sha256':catalog['training_metadata_sha256'],'prior_batch_fingerprint':p['fingerprint'],'evaluation_sha256':file_digest(root/ev.RESULT),'evaluation_plan_sha256':file_digest(root/ev.PLAN),'train_coverage_sha256':file_digest(root/cache.COVERAGE),'metadata_sha256':p['metadata_sha256'],'downloader':acq.repo_identity(root),'selection':{'minimum_annotated_end':MIN_END,'minimum_annotations':MIN_ACTIONS,'preferred_end':PREFERRED_END,'target_support':5,'weights':list(WEIGHTS),'all_new_roles':'additional_train','no_model_scores_used':True},'projected_training_annotations':cov['annotations']+sum(v['annotation_count'] for v in videos),'projected_coverage':projected,'unavailable_assets':unavailable,'acquisition_only':True,'automatic_promotion':False,'independent_test':False}
    plan['fingerprint']=canonical_sha(plan);return plan

def freeze(root,count):
    p=make_plan(root,count);path=root/PLAN
    if path.exists():
        if read_json(path)!=p:raise CohortError('Frozen class-aware plan differs; do not overwrite')
    else:
        for v in p['videos']:
            if (root/OUT_REL/(v['video_id']+'_tsm_windows.json')).exists():raise CohortError('Existing predictions '+v['video_id'])
        write_once(path,p)
    return p

def export(root,p):
    rows=[]
    for v in p['videos']:
        try:
            url=browser.direct_url(root,v);link='<a target="_blank" rel="noopener noreferrer" href="'+html.escape(url,quote=True)+'">Download original MP4</a>'
        except (ValueError,RuntimeError,OSError) as exc:link=html.escape(str(exc))+' — use official downloader'
        if acq.paths(root,v).exists():link='Local file present; audit required'
        rows.append('<tr><td>'+html.escape(v['video_id'])+'.MP4</td><td>'+str(v['annotation_count'])+'</td><td>'+str(v['weighted_deficit_gain'])+'</td><td>'+html.escape(v['expected_md5'])+'</td><td>'+link+'</td></tr>')
    path=root/LINKS;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('<!doctype html><meta charset="utf-8"><title>ActionLens third batch</title><style>body{font:16px system-ui;margin:40px}td,th{padding:10px;text-align:left;border-bottom:1px solid #ccc}</style><h1>ActionLens class-aware training batch</h1><p>Save exact original MP4 filenames in Downloads. Do not transcode or run CMD acquisition for the same files simultaneously. Import after downloads finish.</p><table><tr><th>Filename</th><th>Annotations</th><th>Coverage gain</th><th>Official MD5</th><th>Download</th></tr>'+''.join(rows)+'</table>',encoding='utf-8')
    return {'status':'BROWSER_LINKS_EXPORTED','path':str(path),'count':p['count'],'plan_fingerprint':p['fingerprint']}

def run(root,mode,count=5,workers=3,folder=None):
    if mode not in ('plan','browser','import','acquire','audit') or workers not in (1,2,3):raise CohortError('Invalid mode or worker count')
    with acq.run_lock(root):
        if (root/PLAN).exists() and mode in ('browser','import','audit'):count=read_json(root/PLAN)['count']
        p=freeze(root,count)
        if mode=='plan':return p
        if mode=='browser':return export(root,p)
        if mode=='import' and folder is None:raise CohortError('Browser folder required')
        probe=shutil.which('ffprobe')
        if not probe:raise CohortError('FFprobe required')
        (root/acq.MEDIA).mkdir(parents=True,exist_ok=True);(root/'reports/v250').mkdir(parents=True,exist_ok=True)
        def one(v):
            print('V310_BATCH:',v['video_id'],flush=True)
            try:
                if mode=='acquire':r=acq.acquire_one(root,v,probe)
                elif mode=='import':r=browser.import_one(root,v,probe,folder)
                else:r=acq.media_receipt(acq.paths(root,v),v,probe)
                d=r['video']['duration_seconds']
                if not math.isfinite(d) or d<MIN_END or d+.25<v['annotated_end_seconds']:raise CohortError('Duration inconsistent with annotations')
                return 'verified',r
            except (OSError,ValueError,RuntimeError,TypeError,KeyError,subprocess.SubprocessError) as exc:return 'failures',{'video_id':v['video_id'],'reason':str(exc)[:500]}
        result={'release':'0.31.0','plan_fingerprint':p['fingerprint'],'requested':count,'verified':[],'failures':[],'status':'IN_PROGRESS','acquisition_only':True,'automatic_promotion':False}
        def record(it):
            for key,r in it:result[key].append(r);write_report(root/REPORT,result)
        if mode=='acquire' and workers>1:
            with ThreadPoolExecutor(max_workers=workers) as pool:record(pool.map(one,p['videos']))
        else:record(map(one,p['videos']))
        result['status']='ALL_CLASS_BATCH_MEDIA_VERIFIED' if len(result['verified'])==count else 'CLASS_BATCH_INCOMPLETE';write_report(root/REPORT,result);return result
