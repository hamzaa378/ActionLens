"""Second expansion, frozen nine-policy CPU evaluation; no training or selection."""
from pathlib import Path
from . import second_cache_v290 as second, expanded_evaluation_v270 as fixed
from .training_cohort_v160 import CohortError, read_json, write_report, canonical_sha, file_digest, ANNOTATION_REL
from .epic_actions import read_actions

DIR=Path('reports/v300')
PLAN=DIR/'second_evaluation_plan.json'
RESULT=DIR/'second_evaluation.json'
# Lock the actual acquired five-video cohort; do not derive roles from outcomes.
ROLES={'P10_01':'additional_train','P13_09':'additional_train','P14_09':'additional_train','P15_08':'new_development','P16_01':'new_development'}

def check_roles(p):
    rows=p['videos']
    if len(rows)!=5 or {e['video_id']:e['role'] for e in rows}!=ROLES:
        raise CohortError('Second expansion cohort differs from verified five-video batch')
    if len({e['participant_id'] for e in rows})!=5 or any(e['video_id'].split('_')[0]!=e['participant_id'] or p['all_roles'].get(e['video_id'])!=e['role'] for e in rows):
        raise CohortError('Second expansion participant or role mismatch')

def make_plan(root):
    p=second.freeze(root);check_roles(p)
    a=second.audit(root,p)
    if a['status']!=second.COMPLETE or a.get('missing') or a.get('invalid') or read_json(root/second.REPORT)!=dict(a,run_failures=[]):
        raise CohortError('Complete matching v290 audit required')
    if len(a['complete'])!=5 or {e['video_id']:e['role'] for e in a['complete']}!=ROLES:
        raise CohortError('Second cache audit coverage mismatch')
    return {'release':'0.30.0','status':'SECOND_EVALUATION_PLAN_FROZEN','roles':ROLES,
            'cache_plan_sha256':file_digest(root/second.PLAN),'cache_audit_sha256':file_digest(root/second.REPORT),
            'annotation_sha256':file_digest(root/ANNOTATION_REL),'train_coverage_sha256':p['train_coverage_sha256'],
            'cache_sha256':{e['video_id']:e['sha256'] for e in a['complete']},
            'weights':fixed.WEIGHTS,'policies':{k:list(v) for k,v in fixed.POLICIES.items()},
            'event_rules':{k:fixed.events.RULES[k] for k in sorted({v[2] for v in fixed.POLICIES.values()})},
            'selection_performed':False,'automatic_promotion':False,'independent_test':False}

def freeze(root):
    p=make_plan(root)
    if (root/PLAN).exists():
        if read_json(root/PLAN)!=p:raise CohortError('Frozen second evaluation evidence changed')
    else:write_report(root/PLAN,p)
    return p

def coverage_diagnostics(c):
    result={}
    for key,total in [('verb_counts',97),('noun_counts',300),('pair_counts',None)]:
        counts=list(c[key].values())
        if not counts or any(type(n) is not int or n<1 for n in counts) or sum(counts)!=c['annotations']:
            raise CohortError('Invalid train coverage counts')
        result[key]={'represented':len(counts),'singleton':sum(n==1 for n in counts),'under_five':sum(n<5 for n in counts),'missing':None if total is None else total-len(counts)}
    return result

def run(root,mode):
    if mode not in ('plan','run','audit'):raise CohortError('Unknown mode')
    with second.cache.acq.run_lock(root):
        plan=freeze(root)
        if mode=='plan':return plan
        p=read_json(root/second.PLAN);check_roles(p);per={}
        for e in sorted(p['videos'],key=lambda x:(x['role'],x['video_id'])):
            vid=e['video_id'];path=second.cache.target(root,e,second.DIR)
            if file_digest(path)!=plan['cache_sha256'][vid]:raise CohortError('Second cache changed '+vid)
            records=second.cache.validate(read_json(path),p,e)
            per[vid]=fixed.score(records,e,read_actions(root/ANNOTATION_REL,vid))
            print('V300_EVAL:',vid,e['role'],len(fixed.POLICIES),'policies scored',flush=True)
        cov=read_json(root/second.COVERAGE)
        if canonical_sha(cov)!=plan['train_coverage_sha256']:raise CohortError('Train coverage changed')
        if make_plan(root)!=plan:raise CohortError('Evidence changed during evaluation')
        result={'status':'SECOND_FIXED_POLICIES_NO_PROMOTION','plan_sha256':canonical_sha(plan),'per_video':per,
                'aggregate':fixed.aggregate(per,ROLES),'train_coverage_diagnostics':coverage_diagnostics(cov),
                'selection_performed':False,'weights_updated':False,'automatic_promotion':False,'independent_test':False,
                'note':'Identical v270 fixed policies. EPIC-100 TRAIN videos; fresh ActionLens development only. Shared coarse midpoint agreement; dense agreement descriptive; internal macro AP and tIoU .3 event counts.'}
        path=root/RESULT
        if mode=='audit' or path.exists():
            if read_json(path)!=result:raise CohortError('Second evaluation receipt differs; no overwrite')
        else:write_report(path,result)
        return result
