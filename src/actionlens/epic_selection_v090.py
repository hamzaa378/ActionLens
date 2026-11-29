"""ActionLens v0.9: non-oracle EPIC-100 highlight selection from real TSM windows.

Never imports or reads annotation files. Model classes/confidence come exclusively
from a completed model-inference report. Ground truth is evaluation-only.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import math
from typing import Any

from .pretrained_video import bounded_windows
from .action_selection import _valid_duration

MODEL_NAME = 'OFFICIAL_EPIC100_TSM_RGB_STRICT_WEIGHTS_ONLY'

class EPICSelectionError(ValueError):
    pass


def validate_full_windows(report:dict[str,Any], *, allow_partial_debug:bool=False) -> tuple[list[dict],float,bool]:
    """Reject incomplete, swapped, or non-EPIC prediction reports."""
    if not isinstance(report,dict) or report.get('status')!='MODEL_INFERENCE_COMPLETED_EPIC_LABELS':
        raise EPICSelectionError('Input must be a real EPIC model inference report')
    model=report.get('model')
    if not isinstance(model,dict) or model.get('model_name')!=MODEL_NAME:
        raise EPICSelectionError('Unsupported model or missing checkpoint metadata')
    digest=model.get('checkpoint_sha256')
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest.lower()):
        raise EPICSelectionError('Invalid checkpoint SHA256')
    try:
        duration=float(model['video_duration']);window=float(model['window_seconds']);stride=float(model['stride_seconds'])
    except (KeyError,ValueError,TypeError) as exc:
        raise EPICSelectionError('Missing/invalid inference interval configuration') from exc
    try:expected=bounded_windows(duration,window=window,stride=stride,max_windows=0)
    except ValueError as exc:raise EPICSelectionError(str(exc)) from exc
    full=model.get('full_video_processed') is True
    rows=report.get('raw_windows')
    if not isinstance(rows,list) or not rows:raise EPICSelectionError('Missing model windows')
    if not full and not allow_partial_debug:
        raise EPICSelectionError('Only eight-window pilot detected: run FULL model inference before selection')
    if full and len(rows)!=len(expected):
        raise EPICSelectionError('Full report window count does not match complete video timeline')
    if model.get('window_count')!=len(rows):
        raise EPICSelectionError('Reported inference count does not match raw windows')
    video_ids={r.get('video_id') for r in rows if isinstance(r,dict)}
    if len(video_ids)!=1 or not isinstance(next(iter(video_ids)),str) or not next(iter(video_ids)):
        raise EPICSelectionError('Mixed or missing video IDs')
    validated=[]
    for i,r in enumerate(rows):
        if not isinstance(r,dict) or r.get('window_index')!=i:
            raise EPICSelectionError(f'Unexpected prediction ordering at window {i}')
        a,b=expected[i]
        try:
            start=float(r['window_start']);end=float(r['window_end'])
            v=r['verb_class'];n=r['noun_class'];conf=float(r['confidence'])
        except (KeyError,ValueError,TypeError) as exc:
            raise EPICSelectionError(f'Malformed model window {i}') from exc
        if not isinstance(v,int) or isinstance(v,bool) or not 0<=v<97:
            raise EPICSelectionError(f'Invalid EPIC verb class at window {i}')
        if not isinstance(n,int) or isinstance(n,bool) or not 0<=n<300:
            raise EPICSelectionError(f'Invalid EPIC noun class at window {i}')
        if not (math.isfinite(conf) and 0<=conf<=1):
            raise EPICSelectionError(f'Invalid model confidence at window {i}')
        if not (abs(start-a)<=0.0001 and abs(end-b)<=0.0001):
            raise EPICSelectionError(f'Window {i} timestamps mismatch configured sampling')
        top=r.get('top5')
        if not isinstance(top,list) or not top:
            raise EPICSelectionError(f'Missing top-k class evidence at window {i}')
        top1=top[0]
        if (not isinstance(top1,dict) or top1.get('verb_class')!=v or top1.get('noun_class')!=n or
            not isinstance(top1.get('confidence'),(int,float)) or
            abs(float(top1['confidence'])-conf)>1e-5):
            raise EPICSelectionError(f'Top-1 evidence mismatch at window {i}')
        # The next window's start is used later to partition overlapping clips.
        validated.append({'start':a,'end':b,'confidence':conf,'verb_class':v,'noun_class':n,
                          'pair':(v,n),'video_id':r['video_id']})
    if full and not (validated[0]['start']==0 and validated[-1]['end']>=duration-.0002):
        raise EPICSelectionError('Complete video coverage not established')
    return validated,duration,full


def _merge_adjacent(chosen:list[dict]) -> list[dict]:
    """Join consecutive original-footage clips, preserve duration-weighted importance."""
    out=[]
    for r in sorted(chosen,key=lambda q:(q['start'],q['end'])):
        if out and abs(out[-1]['end']-r['start'])<=.00011:
            prev=out[-1];a=prev['end']-prev['start'];b=r['end']-r['start']
            prev['importance']=(prev['importance']*a+r['importance']*b)/(a+b)
            prev['end']=r['end']
        else:out.append(dict(r))
    return [{'start':round(x['start'],4),'end':round(x['end'],4),
             'importance':round(x['importance'],6)} for x in out]


def select_epic_diverse(report:dict[str,Any], *, ratio:float=.15,
                        max_windows:int=100, reserve_seconds:float=0.25,
                        allow_partial_debug:bool=False) -> dict[str,Any]:
    """Diversity-aware selector for nonoverlapping stride-sized EPIC model cells.

    `reserve_seconds` is a small source-time cushion for frame/codec rounding.
    Selected-duration budget is strictly below the challenge's 15% bound.
    """
    rows,duration,full=validate_full_windows(report,allow_partial_debug=allow_partial_debug)
    _valid_duration(duration,ratio,max_windows)
    if not math.isfinite(reserve_seconds) or not 0<=reserve_seconds<duration*ratio:
        raise EPICSelectionError('Invalid export timing reserve')
    allowance=duration*ratio
    selection_budget=math.floor((allowance-reserve_seconds)*10000)/10000
    if selection_budget < .125:raise EPICSelectionError('Not enough budget for a meaningful segment')
    cells=[]
    for i,r in enumerate(rows):
        # All final candidates are DISJOINT and follow the original video clock.
        end=rows[i+1]['start'] if i+1<len(rows) else r['end']
        if end<=r['start']+.12499:continue
        cells.append({**r,'end':end,'quarter':min(3,int(4*r['start']/duration))})
    if not cells:raise EPICSelectionError('No valid candidate cells')
    selected=[];chosen_indices=set();used_pair=Counter();used_quarter=Counter()
    remaining=selection_budget
    while remaining>=.125 and len(selected)<max_windows and len(chosen_indices)<len(cells):
        best=None
        for i,c in enumerate(cells):
            if i in chosen_indices:continue
            size=min(c['end']-c['start'],remaining)
            if size<.125:continue
            # Confidence is tempered by diminishing returns to repeating one pair.
            novelty=1/math.sqrt(1+used_pair[c['pair']])
            temporal=1/math.sqrt(1+used_quarter[c['quarter']])
            score=.60*c['confidence']+.30*novelty+.10*temporal
            key=(-round(score,10),-round(size,5),c['start'],c['pair'])
            if best is None or key<best[0]:best=(key,i,size,score)
        if best is None:break
        _,i,size,score=best;c=cells[i]
        size=math.floor(size*10000)/10000
        if size<.125:break
        selected.append({'start':round(c['start'],4),'end':round(c['start']+size,4),'importance':score})
        chosen_indices.add(i);used_pair[c['pair']]+=1;used_quarter[c['quarter']]+=1
        remaining=round(selection_budget-sum(x['end']-x['start'] for x in selected),8)
    public=_merge_adjacent(selected)
    used=sum(s['end']-s['start'] for s in public)
    if used>selection_budget+.00015 or used>allowance+.00015:
        raise EPICSelectionError('Selection exceeded budget')
    if any(a['end']>b['start']+.0001 for a,b in zip(public,public[1:])):
        raise EPICSelectionError('Overlapping highlights')
    return {'highlights':public,'selected_seconds':round(used,4),
            'selection_budget_seconds':round(selection_budget,4),
            'challenge_budget_seconds':round(allowance,4),
            'export_timing_reserve_seconds':reserve_seconds,
            'unused_selection_seconds':round(max(0,selection_budget-used),4),
            'source_window_count':len(rows),'candidate_cell_count':len(cells),
            'selected_cell_count':len(selected),'merged_highlight_count':len(public),
            'distinct_predicted_pairs_in_selection':len(used_pair),
            'temporal_quarter_selected_cells':{str(i):used_quarter[i] for i in range(4)},
            'label_space':'EPIC100_VERB_NOUN_MODEL_PREDICTED',
            'complete_source':full,
            'selection_kind':'DIVERSITY_AWARE_EPIC_MODEL_ONLY_NO_ANNOTATIONS',
            'note':'Clip-level classification with stride-derived boundaries, not calibrated event localization.'}
