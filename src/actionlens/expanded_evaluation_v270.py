"""Frozen CPU-only evaluation of expansion caches, no fitting or selection."""
from pathlib import Path
from collections import Counter
from . import expanded_cache_v260 as cache, adaptive_context_v210 as fusion
from . import dense_localization_v230 as dense, event_consolidation_v240 as events
from .training_cohort_v160 import CohortError, read_json, file_digest, canonical_sha, write_report, ANNOTATION_REL, training_catalog
from .epic_actions import read_actions
from .performance_v110 import _gt_alignment
from .action_eval import detection_metrics

PLAN=Path('reports/v270/expanded_evaluation_plan.json')
RESULT=Path('reports/v270/expanded_evaluation.json')
ROLES={'P07_01':'additional_train','P08_01':'additional_train','P09_01':'additional_train','P11_01':'new_development','P12_01':'new_development'}
WEIGHTS={'original':[1.,0.,0.],'short_2s':[0.,1.,0.],'long_60':[.6,.3,.1],'long_70':[.7,.2,.1]}
POLICIES={
 'original_coarse':('original',2.,'control'),
 'original_dense':('original',1.,'control'),
 'long60_coarse':('long_60',2.,'control'),
 'long70_coarse':('long_70',2.,'control'),
 'long60_dense':('long_60',1.,'control'),
 'short2_dense':('short_2s',1.,'control'),
 'short2_floor05':('short_2s',1.,'floor_05'),
 'short2_hysteresis':('short_2s',1.,'support_hysteresis'),
 'short2_bridge':('short_2s',1.,'supported_bridge'),
}

def make_plan(root):
    p=cache.freeze(root) # verifies acquisition receipt, media, original checkpoint and annotations
    if len(p['videos'])!=5 or {e['video_id']:e['role'] for e in p['videos']}!=ROLES:
        raise CohortError('Expansion cohort or roles changed')
    catalog=training_catalog(root)
    if any(catalog['videos'].get(e['video_id'])!=e['participant_id'] for e in p['videos']):
        raise CohortError('Not all expansion videos in official EPIC-100 TRAIN metadata')
    a=cache.audit(root,p); prior=read_json(root/cache.REPORT)
    if a['status']!='ALL_EXPANSION_CACHES_VERIFIED' or prior!=dict(a,run_failures=[]):
        raise CohortError('Complete matching v260 audit required')
    # JSON-stable representation of the fixed policy table.
    return {'release':'0.27.0','status':'FROZEN_EXPANSION_EVALUATION','cache_plan_sha256':file_digest(root/cache.PLAN),
            'cache_audit_sha256':file_digest(root/cache.REPORT),'annotation_sha256':file_digest(root/ANNOTATION_REL),
            'cache_sha256':{e['video_id']:e['sha256'] for e in a['complete']},'roles':ROLES,
            'weights':WEIGHTS,'policies':{k:list(v) for k,v in POLICIES.items()},
            'event_rules':{k:events.RULES[k] for k in sorted({x[2] for x in POLICIES.values()})},
            'selection_performed':False,'automatic_promotion':False,'independent_test':False}

def freeze(root):
    p=make_plan(root)
    if (root/PLAN).exists():
        if read_json(root/PLAN)!=p:raise CohortError('Frozen evaluation evidence changed')
    else:write_report(root/PLAN,p)
    return p

def rows_by_input(records,entry):
    intervals=dense.grid(entry['duration'],1.)
    if [r['interval'] for r in records]!=[list(i) for i in intervals]:raise CohortError('Cache grid changed')
    tops={k:[] for k in WEIGHTS}
    for r in records:
        ps=fusion.probabilities(r['probabilities'])
        for k,w in WEIGHTS.items():tops[k].append(fusion.top5(fusion.blend(ps,w)))
    return {k:dense.top_rows(entry['video_id'],intervals,t) for k,t in tops.items()}

def coarse_rows(rows,duration):
    lookup={(r['window_start'],r['window_end']):r for r in rows}
    wanted=dense.grid(duration,2.)
    if any(i not in lookup for i in wanted):raise CohortError('Coarse grid is not a subset of dense evidence')
    return [dict(lookup[i],window_index=n) for n,i in enumerate(wanted)]

def recognition(rows,gt):
    counts=Counter();skips=Counter();strata={}
    for row in rows:
        g,reason=_gt_alignment(row,gt)
        if g is None:skips[reason]+=1;continue
        key=(g.verb_class,g.noun_class);correct=events.pair(row)==key
        counts.update({'eligible':1,'correct':int(correct),'verb_correct':int(row['verb_class']==key[0]),'noun_correct':int(row['noun_class']==key[1]),'top5_correct':int(key in {events.pair(t) for t in row['top5']})})
        span=g.end-g.start;tag='lt_2s' if span<2 else '2_to_4s' if span<=4 else 'gt_4s'
        s=strata.setdefault(tag,{'eligible':0,'correct':0});s['eligible']+=1;s['correct']+=int(correct)
    out={k:counts[k] for k in ('eligible','correct','verb_correct','noun_correct','top5_correct')}
    return {**out,'agreement':round(out['correct']/out['eligible'],6) if out['eligible'] else None,'skipped':dict(skips),'duration_strata':strata}

def score(records,entry,gt):
    from run_epic_tsm_v080 import segments_from_windows
    if not gt or any(g.video_id!=entry['video_id'] or not (0<=g.verb_class<97 and 0<=g.noun_class<300) or g.end>entry['duration']+.25 for g in gt):raise CohortError('Missing or invalid official training annotations')
    duration=entry['duration'];inputs=rows_by_input(records,entry);out={}
    baseline=recognition(coarse_rows(inputs['original'],duration),gt)
    for name,(source,stride,rule) in POLICIES.items():
        rows=inputs[source];shared=coarse_rows(rows,duration);rec=recognition(shared,gt)
        if rec['eligible']!=baseline['eligible']:raise CohortError('Shared-grid support mismatch')
        decoded=segments_from_windows(shared,duration=duration,stride=2.) if stride==2. else events.decode(rows,duration,rule)
        s=events.evaluate(decoded,gt)
        out[name]={'shared_grid_recognition':rec,'dense_recognition':recognition(rows,gt) if stride==1. else None,
                   'boundary':s['boundary'],'detection':s['detection'],'events':s['events']}
    return {'role':entry['role'],'anchors':len(records),'gt_actions':len(gt),'policies':out}

def aggregate(per, roles=None):
    roles = ROLES if roles is None else roles
    out={}
    for role in ('additional_train','new_development'):
        group={k:v for k,v in per.items() if v['role']==role}
        if set(group)!={k for k,v in roles.items() if v==role}:raise CohortError('Role coverage mismatch')
        summaries={}
        for name in POLICIES:
            s=[v['policies'][name] for v in group.values()];b=[v['policies']['original_coarse'] for v in group.values()]
            n=sum(x['shared_grid_recognition']['eligible'] for x in s);c=sum(x['shared_grid_recognition']['correct'] for x in s);bc=sum(x['shared_grid_recognition']['correct'] for x in b)
            t,f,m=[sum(x['boundary'][k] for x in s) for k in ('tp','fp','fn')];d=[x['detection']['mean_map']-y['detection']['mean_map'] for x,y in zip(s,b)]
            summaries[name]={'shared_eligible':n,'shared_correct':c,'shared_agreement':round(c/n,6) if n else None,'shared_delta_pair':round((c-bc)/n,6) if n else None,
                 'tp':t,'fp':f,'fn':m,'precision':round(t/(t+f),6) if t+f else None,'recall':round(t/(t+m),6) if t+m else None,'f1':round(2*t/(2*t+f+m),6) if 2*t+f+m else None,
                 'mean_internal_map':round(sum(x['detection']['mean_map'] for x in s)/len(s),6),'mean_delta_map':round(sum(d)/len(d),6),'per_video_delta_map':dict(zip(group,[round(x,6) for x in d]))}
        out[role]={'video_ids':list(group),'policies':summaries}
    return out

def run(root,mode):
    with cache.acq.run_lock(root):
        plan=freeze(root)
        if mode=='plan':return plan
        p=read_json(root/cache.PLAN);per={}
        # No policy selection between roles; both receive identical frozen rules.
        for entry in sorted(p['videos'],key=lambda e:(e['role'],e['video_id'])):
            vid=entry['video_id'];path=cache.target(root,entry)
            if file_digest(path)!=plan['cache_sha256'][vid]:raise CohortError('Cache changed '+vid)
            records=cache.validate(read_json(path),p,entry)
            per[vid]=score(records,entry,read_actions(root/ANNOTATION_REL,vid))
            print('V270_EVAL:',vid,entry['role'],len(POLICIES),'policies scored',flush=True)
        if make_plan(root)!=plan:raise CohortError('Evidence changed during evaluation')
        result={'status':'EXPANDED_FIXED_POLICIES_NO_PROMOTION','plan_sha256':canonical_sha(plan),'per_video':per,'aggregate':aggregate(per),
                'selection_performed':False,'weights_updated':False,'automatic_promotion':False,'independent_test':False,
                'note':'EPIC-100 TRAIN videos; new development participants are fresh for ActionLens adaptation only. Internal per-video macro AP; pooled event counts at tIoU .3. Same coarse midpoint grid for paired recognition; dense recognition descriptive only. No retraining.'}
        path=root/RESULT
        if mode=='audit' or path.exists():
            if read_json(path)!=result:raise CohortError('Evaluation receipt differs; no overwrite')
        else:write_report(path,result)
        return result
