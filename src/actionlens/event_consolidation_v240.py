"""Frozen CPU event-decoding ablation on completed v0.23 evidence.
No labels are supplied to the decoder. All participants are previously inspected.
"""
from pathlib import Path
from collections import defaultdict
from . import dense_localization_v230 as dense
from .model_improvement_v180 import ImprovementError,digest_dict
from .training_cohort_v160 import read_json,file_digest
from .head_failure_v190 import FOLDS,write_once
from .action_eval import detection_metrics,validate_predictions,temporal_iou

PLAN=Path('reports/v240/event_consolidation_plan.json')
RESULT=Path('reports/v240/event_consolidation_benchmark.json')
INPUTS=('replay','short_2s','long_weighted')
# Fixed hypotheses, not calibrated confidence thresholds.
RULES={
 'control':{},'floor_05':{'floor':.05},'floor_10':{'floor':.10},'floor_20':{'floor':.20},'floor_30':{'floor':.30},
 'mean_score':{'mean':True},'mean_floor_10':{'mean':True,'floor':.10},
 'support_hysteresis':{'low':.05,'seed':.15},
 'supported_bridge':{'bridge':True},'bridge_mean_floor_10':{'bridge':True,'mean':True,'floor':.10},
 'min_duration_15':{'min_duration':1.5},'same_pair_nms':{'nms':.30},
}

def pair(r):return (r['verb_class'],r['noun_class'])

def bridge_rows(rows):
    """Replace a single interior disagreement only with an observed top-five pair.
    Require both adjacent original labels to agree and support >= half the current score.
    Never cascade changes or use annotation duration.
    """
    out=[dict(r) for r in rows]
    for i in range(1,len(rows)-1):
        a,b,c=rows[i-1:i+2]
        if pair(a)!=pair(c) or pair(b)==pair(a):continue
        candidate=next((t for t in b['top5'] if pair(t)==pair(a)),None)
        if candidate and candidate['confidence']>=.5*b['confidence'] and candidate['confidence']>=.01:
            out[i].update(candidate)
    return out

def nms(events,threshold):
    kept=[];by_pair=defaultdict(list)
    for e in sorted(events,key=lambda x:(-x['confidence'],x['start'],x['end'],pair(x))):
        if any(temporal_iou((e['start'],e['end']),(k['start'],k['end']))>=threshold for k in by_pair[pair(e)]):continue
        kept.append(e);by_pair[pair(e)].append(e)
    return sorted(kept,key=lambda x:(x['start'],x['end'],pair(x)))

def decode(rows,duration,rule):
    """Only prediction evidence; no GT, fitting or per-video tuning."""
    if rule not in RULES:raise ImprovementError('Unknown event policy')
    from run_epic_tsm_v080 import segments_from_windows
    opts=RULES[rule]
    if not opts:return segments_from_windows(rows,duration=duration,stride=1.)
    rows=bridge_rows(rows) if opts.get('bridge') else rows
    groups=[]
    for r in rows:
        conf=float(r['confidence'])
        if conf<opts.get('low',0.):continue
        center=(r['window_start']+r['window_end'])/2
        start=max(0.,center-.5);end=min(duration,center+.5)
        if end<=start:continue
        item={'video_id':r['video_id'],'start':round(start,5),'end':round(end,5),'verb_class':r['verb_class'],'noun_class':r['noun_class'],'confidence':conf}
        if groups and pair(groups[-1][0])==pair(item) and start<=groups[-1][0]['end']+1e-4:
            e,scores=groups[-1];e['end']=round(max(end,e['end']),5);scores.append(conf)
        else:groups.append((item,[conf]))
    out=[]
    for e,scores in groups:
        if max(scores)<opts.get('seed',0.):continue
        e['confidence']=sum(scores)/len(scores) if opts.get('mean') else max(scores)
        if e['confidence']<opts.get('floor',0.) or e['end']-e['start']+1e-8<opts.get('min_duration',0.):continue
        out.append(e)
    if opts.get('nms'):out=nms(out,opts['nms'])
    return validate_predictions(out,video_id=rows[0]['video_id'],duration=duration) if rows else []

def evaluate(events,gt):
    d=dense.boundary_stats(gt,events)
    t,f,n=d['tp'],d['fp'],d['fn'];d['precision']=round(t/(t+f),6) if t+f else None;d['recall']=round(t/(t+n),6) if t+n else None
    return {'boundary':d,'detection':detection_metrics(gt,events),'events':events}

def make_plan(root):
    p=read_json(root/dense.PLAN);a=dense.audit(root,p)
    if a['missing_1s']:raise ImprovementError('Complete all 1-second dense receipts first')
    return {'release':'0.24.0','status':'FROZEN_EXPLORATORY_EVENT_ABLATION','prior_plan_sha256':file_digest(root/dense.PLAN),
            'receipts':{pid:a['complete'][pid+'_1.0']['sha256'] for pid in FOLDS},'inputs':list(INPUTS),'rules':RULES,
            'stride':1.,'checkpoint_sha256':p['checkpoint_sha256'],'automatic_promotion':False,'independent_test':False}

def check_plan(root,plan):
    p=read_json(root/dense.PLAN);dense.validate_plan(root,p)
    expected={'release':'0.24.0','status':'FROZEN_EXPLORATORY_EVENT_ABLATION','prior_plan_sha256':file_digest(root/dense.PLAN),
              'receipts':{pid:file_digest(dense.path_for(root,pid,1.)) for pid in FOLDS},'inputs':list(INPUTS),'rules':RULES,
              'stride':1.,'checkpoint_sha256':p['checkpoint_sha256'],'automatic_promotion':False,'independent_test':False}
    if plan!=expected:raise ImprovementError('Event plan or frozen evidence changed')
    return p

def score_video(records,video,duration,gt,prior_metrics):
    intervals=dense.grid(duration,1.);dense.validate_records(records,intervals,video)
    out={}
    for k in INPUTS:
        rows=dense.top_rows(video,intervals,[r['tops'][k] for r in records]);out[k]={}
        for rule in RULES:
            result=evaluate(decode(rows,duration,rule),gt)
            if rule=='control':
                prior=prior_metrics[k]['dense']
                if result['events']!=prior['events'] or result['detection']!=prior['detection'] or any(result['boundary'][key]!=v for key,v in prior['boundary'].items()):raise ImprovementError('Dense event control reconstruction failed: '+k)
            out[k][rule]=result
    return out

def aggregate(per):
    out={}
    for k in INPUTS:
        out[k]={}
        for rule in RULES:
            scores=[per[p][k][rule] for p in FOLDS];base=[per[p][k]['control'] for p in FOLDS]
            sums={n:sum(s['boundary'][n] for s in scores) for n in ('tp','fp','fn')};t,f,n=(sums[x] for x in ('tp','fp','fn'))
            base_tp=sum(s['boundary']['tp'] for s in base);base_fp=sum(s['boundary']['fp'] for s in base)
            deltas=[s['detection']['mean_map']-b['detection']['mean_map'] for s,b in zip(scores,base)]
            out[k][rule]={**sums,'precision':round(t/(t+f),6) if t+f else None,'recall':round(t/(t+n),6) if t+n else None,'f1':round(2*t/(2*t+f+n),6) if 2*t+f+n else None,
             'mean_internal_map':round(sum(s['detection']['mean_map'] for s in scores)/len(scores),6),'mean_delta_map':round(sum(deltas)/len(deltas),6),'minimum_delta_map':round(min(deltas),6),
             'tp_change':t-base_tp,'fp_change':f-base_fp,'tp_retention_ratio':round(t/base_tp,6) if base_tp else None,
             'per_participant_delta_map':dict(zip(FOLDS,[round(d,6) for d in deltas]))}
    return out

def run(root,plan):
    p=check_plan(root,plan);per={}
    for pid in FOLDS:
        _,report,gt,duration,coarse=dense.inputs(root,p,pid);r=read_json(dense.path_for(root,pid,1.))
        if dense.summarize(p,pid,1.,report,gt,duration,coarse,r['records'],r['elapsed_seconds'])!=r:raise ImprovementError('Dense receipt reconstruction failed: '+pid)
        per[pid]=score_video(r['records'],r['video_id'],duration,gt,r['metrics']);print(f'V240_EVENTS: {pid} {len(INPUTS)*len(RULES)} combinations scored',flush=True)
    check_plan(root,plan)
    return {'release':'0.24.0','status':'RETROSPECTIVE_EVENT_ABLATION_NO_PROMOTION','plan_sha256':digest_dict(plan),'per_participant':per,'aggregate':aggregate(per),'automatic_promotion':False,'independent_test':False,'weights_updated':False,'note':'Counts and TP retention ratios describe totals, not identity-preserving matching. Internal macro AP is not official. No new evaluation participants or learned boundary model.'}
