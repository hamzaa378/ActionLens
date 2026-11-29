"""ActionLens v0.13: post-hoc action-detection error diagnosis, never used for selection.

Produces mutually exclusive TP/FP/FN reasons at declared temporal IoUs for
preregistered methods. Video-specific labels must not be used to tune a method,
choose a winning preset, or improve an official held-out score.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from statistics import mean
from typing import Any
import math

from .action_eval import temporal_iou, validate_predictions, detection_metrics
from .epic_actions import Action
from .temporal_refinement_v120 import PRESET_IDS

BASELINE = 'V080_STRIDE_DERIVED_EVENTS'
METHODS = (BASELINE,) + PRESET_IDS
THRESHOLDS = (0.1, 0.3, 0.5)

class ErrorAuditError(ValueError):
    pass


def _pair(p: dict | Action) -> tuple[int, int]:
    if isinstance(p, Action):
        return p.verb_class, p.noun_class
    return p['verb_class'],p['noun_class']


def _overlap_eligible(a:tuple[float,float], b:tuple[float,float])->bool:
    return min(a[1],b[1])>max(a[0],b[0])


def _record(p:dict)->dict:
    return {'start':p['start'],'end':p['end'],'verb_class':p['verb_class'],
            'noun_class':p['noun_class'],'confidence':p['confidence']}


def audit_method(gt:list[Action], events:list[dict], *, video_id:str, duration:float,
                 tiou:float=0.3, include_event_details:bool=True)->dict[str,Any]:
    if not isinstance(tiou,(float,int)) or isinstance(tiou,bool) or not math.isfinite(tiou) or not 0<tiou<=1:
        raise ErrorAuditError('Temporal IoU must be finite and in (0,1]')
    if not gt or any(g.video_id!=video_id or g.start<0 or g.start>=g.end or g.end>duration+0.25 for g in gt):
        raise ErrorAuditError('Missing, mismatched or invalid annotated actions')
    events=validate_predictions(events,video_id=video_id,duration=duration)
    # Exact one-to-one greedy matching in descending detection score, within class.
    # This mirrors action_eval.detection_metrics and its class-specific AP ranking.
    gt_by_pair=defaultdict(list)
    for i,g in enumerate(gt): gt_by_pair[_pair(g)].append(i)
    ranked=sorted(enumerate(events),key=lambda rec:(-rec[1]['confidence'],rec[1]['start'],rec[1]['end'],rec[1]['verb_class'],rec[1]['noun_class']))
    assigned=set();tp=[];fp=[];boundary=[]
    for idx,p in ranked:
        span=(p['start'],p['end']);pair=_pair(p)
        remaining=[(temporal_iou(span,(gt[j].start,gt[j].end)),j) for j in gt_by_pair.get(pair,[]) if j not in assigned]
        # Mirror action_eval: reverse-ranked overlap ties favor the later GT row.
        good=sorted(remaining,key=lambda z:(-z[0],-z[1]))
        if good and good[0][0]+1e-9 >= tiou:
            score,j=good[0];assigned.add(j)
            start_error=abs(p['start']-gt[j].start);end_error=abs(p['end']-gt[j].end)
            tp.append({'prediction_index':idx,'gt_narration_id':gt[j].narration_id,
                       'iou':round(score,6), 'start_error_seconds':round(start_error,6),
                       'end_error_seconds':round(end_error,6),**_record(p)})
            boundary.append((start_error,end_error,score))
        else:
            same=[(temporal_iou(span,(g.start,g.end)),j) for j,g in enumerate(gt)
                  if _pair(g)==pair and _overlap_eligible(span,(g.start,g.end))]
            different=[(temporal_iou(span,(g.start,g.end)),j) for j,g in enumerate(gt)
                  if _pair(g)!=pair and _overlap_eligible(span,(g.start,g.end))]
            # Tie-breaking and categories are for qualitative *review*, not official scorer.
            if any(j in assigned and s+1e-9>=tiou for s,j in same):
                reason='duplicate_same_pair'
            elif same:
                reason='same_pair_boundary_or_overlap_error'
            elif different:
                reason='wrong_pair_overlapping_annotated_action'
            else:
                reason='no_annotated_temporal_overlap'
            closest=max(same+different,key=lambda t:t[0]) if same or different else None
            fp.append({'prediction_index':idx,'reason':reason,
                       'nearest_gt_narration_id':gt[closest[1]].narration_id if closest else None,
                       'nearest_gt_iou':round(closest[0],6) if closest else 0.,**_record(p)})
    fn=[]
    for j,g in enumerate(gt):
        if j in assigned: continue
        span=(g.start,g.end)
        same=[(temporal_iou(span,(p['start'],p['end'])),p) for p in events
              if _pair(p)==_pair(g) and _overlap_eligible(span,(p['start'],p['end']))]
        different=[(temporal_iou(span,(p['start'],p['end'])),p) for p in events
                   if _pair(p)!=_pair(g) and _overlap_eligible(span,(p['start'],p['end']))]
        if same:
            reason='same_pair_unmatched_or_boundary_error'
        elif different:
            reason='overlapping_wrong_pair'
        else:
            reason='no_prediction_overlap'
        fn.append({'narration_id':g.narration_id,'start':g.start,'end':g.end,
                   'verb':g.verb,'noun':g.noun,'verb_class':g.verb_class,
                   'noun_class':g.noun_class,'reason':reason})
    n_tp=len(tp);n_fp=len(fp);n_fn=len(fn)
    # Numerical sanity must agree with shared scorer; do not silently publish conflicting counts.
    reference=detection_metrics(gt,events,thresholds=(tiou,))['threshold_metrics'][0]
    if (reference['true_positives'],reference['false_positives'],len(gt)-reference['true_positives'])!=(n_tp,n_fp,n_fn):
        raise ErrorAuditError('Error taxonomy and internal AP matcher disagree')
    detail={'video_id':video_id,'tiou':float(tiou),
            'true_positives':n_tp,'false_positives':n_fp,'false_negatives':n_fn,
            'precision':round(n_tp/(n_tp+n_fp),6) if n_tp+n_fp else 0.,
            'recall':round(n_tp/len(gt),6),
            'f1':round(2*n_tp/(2*n_tp+n_fp+n_fn),6) if 2*n_tp+n_fp+n_fn else 0.,
            'false_positive_reasons':dict(sorted(Counter(p['reason'] for p in fp).items())),
            'false_negative_reasons':dict(sorted(Counter(g['reason'] for g in fn).items())),
            'matched_boundary_errors_seconds':{
                'mean_start_absolute_error':round(mean(a for a,b,i in boundary),6) if boundary else None,
                'mean_end_absolute_error':round(mean(b for a,b,i in boundary),6) if boundary else None,
                'mean_temporal_iou':round(mean(i for a,b,i in boundary),6) if boundary else None,
                'matched_count':len(boundary)},
            'caution':'GT used post-hoc only. Overlap-error reasons are diagnostic, not official EPIC matching labels.'}
    if include_event_details:
        detail['event_review']={
            'true_positives':sorted(tp,key=lambda p:(p['start'],p['end'])),
            'false_positives':sorted(fp,key=lambda p:(p['start'],p['end'])),
            'false_negatives':sorted(fn,key=lambda p:(p['start'],p['end']))}
    return detail


def all_methods(gt:list[Action], baseline:list[dict], candidates:dict,*,video_id:str,duration:float)->dict:
    if not isinstance(candidates,dict) or set(candidates)!=set(PRESET_IDS):
        raise ErrorAuditError('Frozen candidate set does not match v0.12')
    groups={BASELINE:baseline}
    for name in PRESET_IDS:
        c=candidates[name]
        if c.get('preset')!=name or not isinstance(c.get('candidate_events'),list):
            raise ErrorAuditError('Invalid frozen preset source')
        groups[name]=c['candidate_events']
    summary={};details={}
    for method in METHODS:
        cases=[]
        for threshold in THRESHOLDS:
            result=audit_method(gt,groups[method],video_id=video_id,duration=duration,tiou=threshold)
            cases.append({key:value for key,value in result.items() if key not in ('event_review','caution')})
            details[(method,threshold)]=result['event_review']
        summary[method]={'source_events':len(groups[method]),'thresholds':cases}
    return {'release':'0.13.0','status':'ONE_VIDEO_EXPLORATORY_ERROR_TAXONOMY_NOT_HELDOUT',
            'video_id':video_id,'ground_truth_instances':len(gt),
            'thresholds':list(THRESHOLDS),'methods':summary,
            'selected_method':None,'gt_used_for_model_or_selection':False,
            'no_independent_accuracy_claim':True,
            'review_details':{method:{str(t):details[(method,t)] for t in THRESHOLDS} for method in METHODS},
            'limitations':['Single repeatedly inspected validation video; no threshold/preset selection permitted',
                           'Internal per-video AP differs from official pooled evaluation',
                           'True action boundaries remain unobserved during inference; no post-hoc tuning',
                           'FP outside annotation ranges is not necessarily background (annotations can be incomplete)']}
