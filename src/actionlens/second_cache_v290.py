"""Second expansion cache, with train-only annotation coverage and frozen lineage."""
from collections import Counter
from pathlib import Path
import math, shutil
from . import expanded_cache_v260 as cache, second_batch_v280 as batch
from .training_cohort_v160 import (CohortError, read_json, write_report, file_digest,
    canonical_sha, CHECKPOINT_REL, ANNOTATION_REL, PINNED_MODEL_COMMIT, load_lock,
    cohort_rows, training_catalog)
from .epic_actions import read_actions

DIR=Path('reports/v290')
PLAN=DIR/'second_cache_plan.json'
REPORT=DIR/'second_cache_audit.json'
COVERAGE=DIR/'train_annotation_coverage.json'
COMPLETE='ALL_SECOND_BATCH_CACHES_VERIFIED'
INCOMPLETE='SECOND_BATCH_CACHE_INCOMPLETE'


def roles_for(root,second):
    first=cache.acq.checked_plan(root)
    old=cohort_rows(load_lock(root))
    rows=[{**r,'role':'additional_train' if r['role']=='train' else 'new_development'} for r in old]+first['videos']+second['videos']
    ids=[r['video_id'] for r in rows];pids=[r['participant_id'] for r in rows]
    if len(set(ids))!=len(ids) or len(set(pids))!=len(pids) or 'P01' in pids:
        raise CohortError('Overlapping participants or videos in experimental cohorts')
    if any(r['role'] not in ('additional_train','new_development') for r in rows):raise CohortError('Unknown cohort role')
    return {r['video_id']:r['role'] for r in rows}


def coverage(root,roles):
    """Only train-role annotations are parsed. No development labels scored or summarized."""
    verbs=Counter();nouns=Counter();pairs=Counter();per={};durations=Counter()
    for vid,role in sorted(roles.items()):
        if role!='additional_train':continue
        actions=read_actions(root/ANNOTATION_REL,vid)
        if not actions or any(a.video_id!=vid or not 0<=a.verb_class<97 or not 0<=a.noun_class<300 or not math.isfinite(a.start) or not math.isfinite(a.end) for a in actions):
            raise CohortError('Invalid training annotations: '+vid)
        v=Counter(a.verb_class for a in actions);n=Counter(a.noun_class for a in actions);p=Counter(f'{a.verb_class}:{a.noun_class}' for a in actions)
        verbs.update(v);nouns.update(n);pairs.update(p)
        for a in actions:
            d=a.end-a.start;durations['lt_2s' if d<2 else '2_to_4s' if d<=4 else 'gt_4s']+=1
        per[vid]={'annotations':len(actions),'unique_verbs':len(v),'unique_nouns':len(n),'unique_pairs':len(p)}
    if not per:raise CohortError('No training videos')
    return {'status':'TRAIN_ANNOTATION_COVERAGE_ONLY','train_videos':len(per),'development_videos_excluded':sum(r=='new_development' for r in roles.values()),
        'annotation_sha256':file_digest(root/ANNOTATION_REL),'per_video':per,'annotations':sum(verbs.values()),
        'unique_verbs':len(verbs),'unique_nouns':len(nouns),'unique_pairs':len(pairs),
        'verb_counts':{str(k):v for k,v in sorted(verbs.items())},'noun_counts':{str(k):v for k,v in sorted(nouns.items())},'pair_counts':dict(sorted(pairs.items())),
        'duration_strata':{k:durations[k] for k in ('lt_2s','2_to_4s','gt_4s')},'development_labels_scored':False,'weights_updated':False,'independent_test':False}


def make_plan(root):
    prior=read_json(root/batch.PLAN);p=batch.freeze(root,prior['count']);receipt=read_json(root/batch.REPORT)
    if receipt.get('status')!='ALL_SECOND_BATCH_MEDIA_VERIFIED' or receipt.get('plan_fingerprint')!=p['fingerprint'] or receipt.get('failures')!=[] or receipt.get('requested')!=p['count']:
        raise CohortError('Complete matching second acquisition audit required')
    if p['count'] not in (3,4,5) or len(p['videos'])!=p['count']:raise CohortError('Invalid second batch count')
    by_id={r['video_id']:r for r in receipt['verified']}
    if len(receipt['verified'])!=p['count'] or set(by_id)!={r['video_id'] for r in p['videos']}:raise CohortError('Second acquisition receipt coverage mismatch')
    catalog=training_catalog(root);roles=roles_for(root,p)
    if any(vid not in catalog['videos'] for vid in roles):raise CohortError('Cohort video outside official train metadata')
    if catalog['training_metadata_sha256']!=p['source_train_sha256']:raise CohortError('Annotation source changed')
    if file_digest(root/CHECKPOINT_REL)!=cache.EXPECTED_CHECKPOINT:raise CohortError('Original checkpoint mismatch')
    ffprobe=shutil.which('ffprobe')
    if not ffprobe:raise CohortError('FFprobe required')
    entries=[]
    for row in p['videos']:
        vid=row['video_id'];actual=cache.acq.media_receipt(cache.acq.paths(root,row),row,ffprobe)
        if actual!=by_id[vid]:raise CohortError('Second acquisition receipt changed '+vid)
        duration=float(actual['video']['duration_seconds'])
        if duration<batch.MIN_END or duration+.25<row['annotated_end_seconds']:raise CohortError('Media duration inconsistent '+vid)
        entries.append({**row,'media_sha256':actual['sha256'],'duration':duration,'width':actual['video']['width'],'height':actual['video']['height'],'anchors':len(cache.grid(duration,1.))})
    cov=coverage(root,roles)
    plan={'release':'0.29.0','status':'SECOND_CACHE_PLAN_FROZEN','acquisition_fingerprint':p['fingerprint'],
        'annotation_sha256':catalog['training_metadata_sha256'],'checkpoint_sha256':cache.EXPECTED_CHECKPOINT,'source_commit':PINNED_MODEL_COMMIT,
        'stride':1.,'scales':[4.,2.,1.],'videos':entries,'all_roles':roles,'train_coverage_sha256':canonical_sha(cov),
        'labels_scored':False,'development_labels_scored':False,'automatic_promotion':False,'independent_test':False}
    return plan,cov


def freeze(root):
    plan,cov=make_plan(root)
    for path,obj in ((PLAN,plan),(COVERAGE,cov)):
        if (root/path).exists() and read_json(root/path)!=obj:raise CohortError('Frozen second cache evidence changed: '+str(path))
    for path,obj in ((PLAN,plan),(COVERAGE,cov)):
        if not (root/path).exists():write_report(root/path,obj)
    return plan


def audit(root,plan):
    result=cache.audit(root,plan,directory=DIR)
    result['status']=COMPLETE if not result['missing'] and not result['invalid'] else INCOMPLETE
    result['plan_sha256']=canonical_sha(plan);result['train_coverage_sha256']=plan['train_coverage_sha256']
    result['development_labels_scored']=False
    return result


def run(root,mode):
    if mode not in ('plan','run','audit'):raise CohortError('Unknown mode')
    with cache.acq.run_lock(root):
        plan=freeze(root)
        if mode=='plan':return plan
        failures=[];bind=None
        if mode=='run':
            for e in plan['videos']:
                try:
                    path=cache.target(root,e,DIR)
                    if path.exists():
                        cache.validate(read_json(path),plan,e);print('V290_CACHE: VERIFIED_SKIP '+e['video_id'],flush=True);continue
                    if shutil.disk_usage(root).free<1024**3:raise CohortError('Less than 1 GiB free; cache generation blocked')
                    if bind is None:bind=cache.native_predictor(root)
                    print('V290_CACHE: START '+e['video_id'],flush=True)
                    cache.collect(root,plan,e,bind(e),directory=DIR,progress_prefix='V290_CACHE')
                except (ValueError,RuntimeError,KeyError,TypeError,OSError) as exc:
                    failures.append({'video_id':e['video_id'],'reason':str(exc)[:500]});print('V290_CACHE_FAILED:',failures[-1],flush=True)
        result=audit(root,plan);result['run_failures']=failures
        if failures:result['status']=INCOMPLETE
        write_report(root/REPORT,result);return result
