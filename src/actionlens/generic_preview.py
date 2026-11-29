"""Separate generic Kinetics-400 preview, deliberately NOT EPIC-labelled."""
from __future__ import annotations
import math
from typing import Any
from .action_selection import _valid_duration


class GenericPreviewError(ValueError):
    pass


def select_generic_windows(report: dict[str,Any], *, ratio:float=.15,
                           allow_partial_debug:bool=False,max_segments:int=30) -> dict[str,Any]:
    if report.get('label_space') != 'KINETICS_400_NOT_EPIC_VERB_NOUN':
        raise GenericPreviewError('Input must be a genuine generic Kinetics report')
    if report.get('status') != 'GENERIC_PRETRAINED_VIDEO_INFERENCE_NOT_CHALLENGE_READY':
        raise GenericPreviewError('Unexpected model report status')
    duration=float(report.get('duration_seconds',0))
    _valid_duration(duration,ratio,max_segments)
    complete=report.get('full_video_processed') is True
    if not complete and not allow_partial_debug:
        raise GenericPreviewError('Only partial windows were inferred; run RUN_22 full inference before summarizing')
    rows=report.get('predictions')
    if not isinstance(rows,list) or not rows:
        raise GenericPreviewError('No model predictions')
    # Convert sliding-window predictions to non-overlapping stride-length candidates.
    # The second half of each window is associated with the same label when no
    # additional window follows. This intentionally isn't action localization.
    sorted_rows=sorted(rows,key=lambda r:float(r['start']))
    candidates=[];seen_labels=set()
    for i,r in enumerate(sorted_rows):
        try:
            a,b=float(r['start']),float(r['end'])
            p=float(r['top1_confidence']);label=str(r['top1_label'])
        except (KeyError,TypeError,ValueError) as exc:
            raise GenericPreviewError('Invalid generic model row') from exc
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(p)
                and 0<=a<b<=duration+.002 and 0<=p<=1 and label.strip()):
            raise GenericPreviewError('Invalid confidence or interval in model row')
        next_start= float(sorted_rows[i+1]['start']) if i+1<len(sorted_rows) else duration
        start=max(0,a);end=min(b,max(a,next_start),duration)
        if end-start < .125:continue
        # For a full report last window is [last start,duration].
        candidates.append({'start':start,'end':end,'confidence':p,'label':label})
    labels={c['label'] for c in candidates}
    frequencies={label:sum(1 for c in candidates if c['label']==label) for label in labels}
    candidates.sort(key=lambda e:(-(.75*e['confidence']+.25/frequencies[e['label']]),e['start']))
    budget=duration*ratio;remaining=budget;chosen=[]
    for c in candidates:
        if remaining < .125 or len(chosen)>=max_segments:break
        a,b=c['start'],c['end'];length=min(b-a,remaining)
        if length < .125:continue
        score=round(.75*c['confidence']+.25/frequencies[c['label']],6)
        chosen.append({'start':round(a,4),'end':round(a+length,4),'importance':score,
                       'generic_kinetics_label':c['label']})
        remaining-=length
    chosen.sort(key=lambda x:x['start'])
    if any(a['end']>b['start']+1e-5 for a,b in zip(chosen,chosen[1:])):
        raise GenericPreviewError('Overlapping generic candidate windows')
    public=[{k:r[k] for k in ('start','end','importance')} for r in chosen]
    used=sum(r['end']-r['start'] for r in public)
    if used > budget+.0002:raise GenericPreviewError('Budget exceeded')
    return {'highlights':public, 'debug_segments':chosen,'selected_seconds':round(used,4),
            'budget_seconds':round(budget,4),'source_windows':len(rows),
            'source_labels':len(labels),'input_complete':complete,
            'status':'GENERIC_KINETICS_PREVIEW_NOT_EPIC_ACTION_AWARE',
            'warning':'Kinetics-400 categories are out-of-domain for EPIC. No EPIC verb/noun actions, official AP or challenge-ready labels are claimed.'}
