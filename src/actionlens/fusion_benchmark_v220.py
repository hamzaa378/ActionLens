"""CPU-only exploratory fusion policies on already-inspected train participants.
Never access new development annotations or update the production checkpoint.
"""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict
from . import adaptive_context_v210 as prior
from . import temporal_context_v200 as old
from .model_improvement_v180 import ImprovementError, digest_dict
from .training_cohort_v160 import read_json, file_digest
from .head_failure_v190 import FOLDS, write_once
from .performance_v110 import _gt_alignment

PLAN=Path('reports/v220/fusion_benchmark_plan.json')
RESULT=Path('reports/v220/fusion_benchmark.json')
# Explicit finite hypothesis set, NOT a fitted unconstrained search.
FIXED={'long_80':(.8,.2,0.),'long_70':(.7,.2,.1),'long_60':(.6,.3,.1),
       'long_50':(.5,.35,.15),'two_70':(.7,.3,0.),'two_40':(.4,.6,0.)}
NEW=tuple(FIXED)+('entropy_gate','consensus_gate','separate_entropy')
POLICIES=('replay','short_2s','short_1s','fusion_4s_2s_1s')+prior.STRATEGIES+NEW
RULES={'entropy_gate':'Normalized marginal entropy; weight = (0.55,0.30,0.15) * exp(-3*mean_entropy), normalized',
       'consensus_gate':'If all scales agree in top joint pair, weights=(0.5,0.35,0.15); otherwise (0.75,0.20,0.05)',
       'separate_entropy':'Verb and noun independently weight by normalized entropy, same prior and exponent'}

def entropy(p):
    import numpy as np
    p=np.asarray(p,dtype=float);q=p[p>0]
    return float(-np.sum(q*np.log(q))/np.log(p.size))

def entropy_weights(es):
    import numpy as np
    w=np.asarray([.55,.30,.15])*np.exp(-3*np.asarray(es,dtype=float))
    return w/w.sum()

def new_matrices(ps):
    import numpy as np
    joints=[prior.joint(p) for p in ps]
    def blend(w):return sum(float(a)*j for a,j in zip(w,joints))
    mats={k:blend(w) for k,w in FIXED.items()}
    ev=[entropy(p[0]) for p in ps];en=[entropy(p[1]) for p in ps]
    mats['entropy_gate']=blend(entropy_weights([(a+b)/2 for a,b in zip(ev,en)]))
    tops=[(int(np.argmax(v)),int(np.argmax(n))) for v,n in ps]
    mats['consensus_gate']=blend((.5,.35,.15) if len(set(tops))==1 else (.75,.20,.05))
    mats['separate_entropy']=prior.joint((sum(w*p[0] for w,p in zip(entropy_weights(ev),ps)),sum(w*p[1] for w,p in zip(entropy_weights(en),ps))))
    return mats

def generate_new(base,cache):
    if len(base)!=len(cache) or not base:raise ImprovementError('Incomplete cache')
    rows={k:[] for k in NEW}
    for r,e in zip(base,cache):
        for k,m in new_matrices(prior.probabilities(e)).items():rows[k].append(old.with_top(r,prior.top5(m)))
    return rows

def confidence_metrics(rows,gt):
    # Correctness proxy: joint top1 score vs exact joint correctness, not full calibration.
    bins=[[0,0.,0] for _ in range(10)];sq=0.;n=0;ranked=[]
    for r in rows:
        truth,_=_gt_alignment(r,gt)
        if truth is None:continue
        hit=int(old.pair(r)==(truth.verb_class,truth.noun_class));c=float(r['confidence']);idx=min(9,int(c*10))
        b=bins[idx];b[0]+=1;b[1]+=c;b[2]+=hit;n+=1;sq+=(c-hit)**2;ranked.append((c,hit))
    if not n:raise ImprovementError('No eligible confidence evidence')
    # Group equal scores together: never break confidence ties using correctness labels.
    groups=defaultdict(lambda:[0,0]);
    for c,hit in ranked:groups[c][0]+=1;groups[c][1]+=hit
    risk=[];accepted=correct=0
    for c,(count,hits) in sorted(groups.items(),reverse=True):
        accepted+=count;correct+=hits;risk.append({'threshold':c,'accepted':accepted,'coverage':round(accepted/n,6),'risk':round(1-correct/accepted,6)})
    return {'eligible':n,'brier':round(sq/n,6),'ece_10':round(sum(abs(s-h) for _,s,h in bins)/n,6),
            'bins':[{'count':a,'mean_confidence':round(b/a,6) if a else None,'agreement':round(c/a,6) if a else None} for a,b,c in bins],
            'risk_coverage':[{**next(x for x in risk if x['accepted']>=t*n),'requested_coverage':t} for t in (.25,.5,.75,1.)]}

def aggregate(ms):
    if not ms:raise ImprovementError('No participants')
    n=sum(m['eligible'] for m in ms);b=sum(m['baseline_correct'] for m in ms);c=sum(m['candidate_correct'] for m in ms)
    if not n:raise ImprovementError('No eligible windows')
    strata={}
    for m in ms:
        for k,v in m['duration_strata'].items():
            d=strata.setdefault(k,dict(support=0,baseline_correct=0,candidate_correct=0))
            for a in d:d[a]+=v[a]
    return {'eligible':n,'baseline_correct':b,'candidate_correct':c,'pooled_pair_agreement':round(c/n,6),
            'pooled_delta_pair':round((c-b)/n,6),'mean_delta_pair':round(sum(m['delta_pair'] for m in ms)/len(ms),6),
            'mean_delta_map':round(sum(m['delta_map'] for m in ms)/len(ms),6),'minimum_delta_pair':min(m['delta_pair'] for m in ms),
            'corrected':sum(m['corrected'] for m in ms),'introduced':sum(m['introduced'] for m in ms),'duration_strata':strata}

def choose(fit):
    """Fit-only selection. Maximize equal-participant agreement subject to no regression per fit participant or mean mAP.
    Ties prefer baseline, then policy declaration order. No held-out scores accepted here.
    """
    if len(fit)!=2 or any(set(x)!=set(POLICIES) for x in fit.values()):raise ImprovementError('Exactly two complete fitting participants required')
    scores={k:aggregate([x[k] for x in fit.values()]) for k in POLICIES}
    eligible=[k for k in POLICIES if scores[k]['minimum_delta_pair']>=0 and scores[k]['mean_delta_map']>=0]
    if 'replay' not in eligible:raise ImprovementError('Replay is not a valid fallback')
    winner=max(eligible,key=lambda k:scores[k]['mean_delta_pair'])
    return winner,scores[winner]

def lopo(by_pid):
    if set(by_pid)!=set(FOLDS):raise ImprovementError('Only original three inspected train participants allowed')
    results=[]
    for held in FOLDS:
        fit={p:by_pid[p] for p in FOLDS if p!=held};winner,fit_summary=choose(fit)
        results.append({'heldout_train_participant':held,'fit_participants':list(fit),'selected_policy':winner,'fit_summary':fit_summary,'heldout_metrics':by_pid[held][winner]})
    return {'folds':results,'aggregate':aggregate([r['heldout_metrics'] for r in results]),'independent_test':False,
            'caution':'Policy family designed after observing these participants; retrospective LOPO is not independent evidence.'}

def make_plan(root):
    pp=read_json(root/prior.PLAN);a=prior.audit(root,pp)
    if a['missing'] or a['status']!='ADAPTIVE_COMPLETE_EXPLORATORY':raise ImprovementError('Complete v0.21 audit first')
    return {'release':'0.22.0','status':'FROZEN_RETROSPECTIVE_CPU_POLICY_BENCHMARK','participants':list(FOLDS),
            'prior_plan_sha256':file_digest(root/prior.PLAN),'cache_sha256':{p:file_digest(prior.target(root,p)) for p in FOLDS},
            'checkpoint_sha256':pp['checkpoint_sha256'],'policies':list(POLICIES),'fixed_weights':{k:list(w) for k,w in FIXED.items()},'rules':RULES,
            'selection':'Fit two participants only; maximize mean agreement gain, require nonnegative fit-participant agreement gains and mean mAP gain; ties use policy order.',
            'expansion_proposal':pp['expansion_proposal'],'weights_updated':False,'automatic_promotion':False,'independent_test':False}

def run(root,plan):
    if plan!=make_plan(root):raise ImprovementError('Plan or v0.21 source evidence changed')
    pp=read_json(root/prior.PLAN);op=read_json(root/old.PLAN);by_pid={};confidence={}
    for p in FOLDS:
        r=read_json(prior.target(root,p));_,report,gt=old.source(root,op,p);base=report['raw_windows'];duration=float(report['model']['video_duration'])
        rows,_=prior.generate(base,r['cache']);rows.update(generate_new(base,r['cache']))
        by_pid[p]={};confidence[p]={}
        for k in POLICIES:
            by_pid[p][k]=old.metrics(base,rows[k],gt,duration,report['event_predictions'])
            confidence[p][k]=confidence_metrics(rows[k],gt)
        print(f'V220_CPU: {p} {len(POLICIES)} policies scored',flush=True)
        if file_digest(prior.target(root,p))!=plan['cache_sha256'][p]:raise ImprovementError('Cache changed during computation')
    return {'release':'0.22.0','status':'RETROSPECTIVE_CPU_BENCHMARK_NO_PROMOTION','plan_sha256':digest_dict(plan),
            'per_participant':by_pid,'aggregate':{k:aggregate([by_pid[p][k] for p in FOLDS]) for k in POLICIES},
            'correctness_proxy_calibration':confidence,'retrospective_lopo':lopo(by_pid),'weights_updated':False,'automatic_promotion':False,'independent_test':False}
