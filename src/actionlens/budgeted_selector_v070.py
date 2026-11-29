"""Deterministic, budget-filling generic model preview with diminishing label repetition.

IMPORTANT: Kinetics-400 labels are not EPIC verb/noun labels. This module
never reads ground truth; any comparisons to GT must happen post hoc.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import math
from typing import Any

from .action_selection import _valid_duration

class DiverseSelectionError(ValueError):
    pass


def candidate_windows(report:dict[str,Any], *, allow_partial_debug:bool=False) -> tuple[list[dict],float,bool]:
    if report.get('label_space')!='KINETICS_400_NOT_EPIC_VERB_NOUN' or report.get('status')!='GENERIC_PRETRAINED_VIDEO_INFERENCE_NOT_CHALLENGE_READY':
        raise DiverseSelectionError('Input is not a verified-format generic Kinetics inference report')
    try:duration=float(report['duration_seconds'])
    except (KeyError,ValueError,TypeError) as exc:raise DiverseSelectionError('Missing video duration') from exc
    if not (math.isfinite(duration) and 1<=duration<=3600):raise DiverseSelectionError('Invalid duration')
    complete=report.get('full_video_processed') is True
    if not complete and not allow_partial_debug:
        raise DiverseSelectionError('Full-video inference required, partial report rejected')
    rows=report.get('predictions')
    if not isinstance(rows,list) or not rows:raise DiverseSelectionError('Missing model predictions')
    windows=[];used_starts=set()
    for i,r in enumerate(sorted(rows,key=lambda r:float(r['start']))):
        try:
            a=float(r['start']);b=float(r['end']);p=float(r['top1_confidence']);label=str(r['top1_label']).strip()
        except (KeyError,ValueError,TypeError) as exc:raise DiverseSelectionError(f'Malformed prediction row {i}') from exc
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(p) and 0<=a<b<=duration+.005 and 0<=p<=1 and label):
            raise DiverseSelectionError(f'Invalid interval/confidence/label at row {i}')
        if round(a,4) in used_starts:raise DiverseSelectionError('Duplicate model window starts')
        used_starts.add(round(a,4))
        windows.append({'start':a,'end':min(duration,b),'confidence':p,'label':label})
    # Convert model predictions into nonoverlapping stride-duration candidates.
    for i,row in enumerate(windows):
        if i+1<len(windows):row['end']=min(row['end'],windows[i+1]['start'])
        if row['end']-row['start']<.125:raise DiverseSelectionError('Zero or too-short candidate window')
    if complete and windows[0]['start']>.25:raise DiverseSelectionError('Complete report must start near zero')
    if complete and windows[-1]['end']<duration-.25:raise DiverseSelectionError('Complete report misses video tail')
    return windows,duration,complete


def _merge_adjacent(selected:list[dict], *, tolerance:float=.00015) -> list[dict]:
    """Merge consecutive selections to reduce MP4 cuts; average score by duration."""
    if not selected:return []
    selected=sorted(selected,key=lambda x:(x['start'],x['end']))
    merged=[]
    for row in selected:
        if merged and abs(row['start']-merged[-1]['end'])<=tolerance:
            old=merged[-1];prev=old['end']-old['start'];extra=row['end']-row['start']
            old['importance']=(old['importance']*prev+row['importance']*extra)/(prev+extra)
            old['end']=row['end'];old['labels'].add(row['label'])
        else:merged.append({'start':row['start'],'end':row['end'],'importance':row['importance'],'labels':{row['label']}})
    return [{'start':round(x['start'],4),'end':round(x['end'],4), 'importance':round(x['importance'],6)} for x in merged]


def select_diverse_generic(report:dict[str,Any], *, ratio:float=.15,
                           max_segments:int=80,allow_partial_debug:bool=False,
                           confidence_weight:float=.72,diversity_weight:float=.20,
                           time_weight:float=.08) -> dict[str,Any]:
    windows,duration,complete=candidate_windows(report,allow_partial_debug=allow_partial_debug)
    _valid_duration(duration,ratio,max_segments)
    weights=[confidence_weight,diversity_weight,time_weight]
    if any(not math.isfinite(w) or w<0 for w in weights) or not math.isclose(sum(weights),1.,abs_tol=1e-7):
        raise DiverseSelectionError('Feature weights must be nonnegative and sum to 1')
    budget=duration*ratio
    counts=Counter(x['label'] for x in windows)
    label_used=defaultdict(int);time_used=defaultdict(int)
    # Four temporal quarters are used solely as a diversity prior, NOT for ground-truth matching.
    selected=[];chosen_idxs=set();remaining=budget
    while remaining>=.125 and len(selected)<max_segments and len(chosen_idxs)<len(windows):
        choices=[]
        for i,w in enumerate(windows):
            if i in chosen_idxs:continue
            length=min(w['end']-w['start'],remaining)
            if length<.125:continue
            q=min(3,int(4*w['start']/duration))
            # Diminishing reward per repeat; no hard cap when other labels are absent.
            rarity=1/math.sqrt(1+label_used[w['label']])
            time_spread=1/math.sqrt(1+time_used[q])
            score=confidence_weight*w['confidence']+diversity_weight*rarity+time_weight*time_spread
            # Selection is deterministic; greater duration useful at exact tie.
            choices.append((-round(score,12),-length,w['start'],i,q,score))
        if not choices:break
        choices.sort()
        _,_,_,idx,quarter,score=choices[0]
        chosen_idxs.add(idx);w=windows[idx]
        length=min(w['end']-w['start'],remaining)
        # Round timestamps conservatively to 4 decimals without exceeding budget.
        start=round(w['start'],4)
        end=math.floor((start+length+1e-9)*10000)/10000
        if end-start<.125:break
        selected.append({'start':start,'end':end,'importance':score,'label':w['label']})
        remaining-=end-start
        label_used[w['label']]+=1;time_used[quarter]+=1
    public=_merge_adjacent(selected)
    used=round(sum(x['end']-x['start'] for x in public),4)
    if used>budget+.0002:raise DiverseSelectionError('Budget exceeded')
    if any(a['end']>b['start']+.00011 for a,b in zip(public,public[1:])):raise DiverseSelectionError('Overlap after selection')
    return {'highlights':public,'debug':{
        'selected_label_histogram':dict(sorted(label_used.items())),
        'source_label_histogram':dict(sorted(counts.items())),
        'temporal_quarter_histogram':{str(k):time_used[k] for k in range(4)},
        'selected_raw_windows':len(selected),'merged_highlight_segments':len(public),
        'candidate_windows':len(windows)},
        'selected_seconds':used,'budget_seconds':round(budget,4),
        'unused_budget_seconds':round(max(0,budget-used),4),
        'selection_fraction':round(used/duration,6),
        'complete_source':complete,'status':'DIVERSE_GENERIC_KINETICS_NOT_EPIC_OR_CHALLENGE_READY',
        'warning':'Generic Kinetics-400 confidence and pseudo-label diversity only. No EPIC annotations used; not EPIC model inference or challenge score.'}
