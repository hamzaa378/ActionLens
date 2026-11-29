"""Third training-only expansion cache; verified originals and immutable lineage."""
from pathlib import Path
import math, shutil
from . import expanded_cache_v260 as cache, class_batch_v310 as batch
from . import second_cache_v290 as prior, second_batch_v280 as second
from .training_cohort_v160 import (CohortError, read_json, write_report, file_digest,
    canonical_sha, CHECKPOINT_REL, ANNOTATION_REL, PINNED_MODEL_COMMIT, training_catalog)
DIR=Path('reports/v320')
PLAN=DIR/'third_cache_plan.json'
REPORT=DIR/'third_cache_audit.json'
COVERAGE=DIR/'train_annotation_coverage.json'
COMPLETE='ALL_CLASS_BATCH_CACHES_VERIFIED'
INCOMPLETE='CLASS_BATCH_CACHE_INCOMPLETE'


def roles_for(root,p):
    roles=prior.roles_for(root,read_json(root/second.PLAN))
    old_participants={v.split('_')[0] for v in roles}
    if 'P01' in old_participants:raise CohortError('Demo participant in cohort')
    roles=dict(roles)
    for r in p['videos']:
        vid=r['video_id'];pid=r['participant_id']
        if pid in old_participants or pid=='P01' or vid.split('_')[0]!=pid or r['role']!='additional_train' or vid in roles:
            raise CohortError('Invalid third batch role or participant overlap')
        roles[vid]='additional_train';old_participants.add(pid)
    return roles


def check_projection(p,cov):
    if cov['annotations']!=p['projected_training_annotations']:
        raise CohortError('Annotation total differs from frozen selection')
    for kind in batch.KINDS:
        counts=cov[kind]
        actual={'represented':len(counts),'singleton':sum(n==1 for n in counts.values()),'under_five':sum(n<5 for n in counts.values())}
        if actual!=p['projected_coverage'][kind]:raise CohortError('Class coverage differs from projection: '+kind)
    for row in p['videos']:
        if cov['per_video'][row['video_id']]['annotations']!=row['annotation_count']:
            raise CohortError('Per-video training annotation count changed')


def make_plan(root):
    locked=read_json(root/batch.PLAN);p=batch.freeze(root,locked['count']);receipt=read_json(root/batch.REPORT)
    if receipt.get('status')!='ALL_CLASS_BATCH_MEDIA_VERIFIED' or receipt.get('plan_fingerprint')!=p['fingerprint'] or receipt.get('failures')!=[] or receipt.get('requested')!=p['count']:
        raise CohortError('Complete matching third acquisition audit required')
    if p['count'] not in (3,4,5) or len(p['videos'])!=p['count']:raise CohortError('Invalid third batch count')
    by_id={r['video_id']:r for r in receipt['verified']}
    if len(receipt['verified'])!=p['count'] or set(by_id)!={r['video_id'] for r in p['videos']}:raise CohortError('Third acquisition receipt coverage mismatch')
    catalog=training_catalog(root);roles=roles_for(root,p)
    if any(vid not in catalog['videos'] for vid in roles):raise CohortError('Cohort video outside official train metadata')
    if catalog['training_metadata_sha256']!=p['source_train_sha256']:raise CohortError('Annotation source changed')
    if file_digest(root/CHECKPOINT_REL)!=cache.EXPECTED_CHECKPOINT:raise CohortError('Original checkpoint mismatch')
    ffprobe=shutil.which('ffprobe')
    if not ffprobe:raise CohortError('FFprobe required')
    entries=[]
    for row in p['videos']:
        vid=row['video_id'];actual=cache.acq.media_receipt(cache.acq.paths(root,row),row,ffprobe)
        if actual.get('status')!='MD5_AND_FFPROBE_VERIFIED' or actual!=by_id[vid]:raise CohortError('Third acquisition receipt changed '+vid)
        duration=float(actual['video']['duration_seconds'])
        if not math.isfinite(duration) or duration<batch.MIN_END or duration+.25<row['annotated_end_seconds']:raise CohortError('Media duration inconsistent '+vid)
        entries.append({**row,'media_sha256':actual['sha256'],'duration':duration,'width':actual['video']['width'],'height':actual['video']['height'],'anchors':len(cache.grid(duration,1.))})
    cov=prior.coverage(root,roles)
    check_projection(p,cov)
    plan={'release':'0.32.0','status':'CLASS_CACHE_PLAN_FROZEN','acquisition_fingerprint':p['fingerprint'],
        'acquisition_receipt_sha256':file_digest(root/batch.REPORT),'annotation_sha256':catalog['training_metadata_sha256'],'checkpoint_sha256':cache.EXPECTED_CHECKPOINT,'source_commit':PINNED_MODEL_COMMIT,
        'stride':1.,'scales':[4.,2.,1.],'videos':entries,'all_roles':roles,'train_coverage_sha256':canonical_sha(cov),
        'labels_scored':False,'development_labels_scored':False,'automatic_promotion':False,'independent_test':False}
    return plan,cov


def freeze(root):
    plan,cov=make_plan(root)
    for path,obj in ((PLAN,plan),(COVERAGE,cov)):
        if (root/path).exists() and read_json(root/path)!=obj:raise CohortError('Frozen third cache evidence changed: '+str(path))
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
                        cache.validate(read_json(path),plan,e);print('V320_CACHE: VERIFIED_SKIP '+e['video_id'],flush=True);continue
                    if shutil.disk_usage(root).free<2*1024**3:raise CohortError('Less than 2 GiB free; cache generation blocked')
                    if bind is None:bind=cache.native_predictor(root)
                    print('V320_CACHE: START '+e['video_id'],flush=True)
                    cache.collect(root,plan,e,bind(e),directory=DIR,progress_prefix='V320_CACHE')
                except (ValueError,RuntimeError,KeyError,TypeError,OSError) as exc:
                    failures.append({'video_id':e['video_id'],'reason':str(exc)[:500]});print('V320_CACHE_FAILED:',failures[-1],flush=True)
        result=audit(root,plan);result['run_failures']=failures
        if failures:result['status']=INCOMPLETE
        write_report(root/REPORT,result);return result
