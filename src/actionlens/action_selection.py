"""Non-oracle temporal selection from *model-generated* EPIC verb/noun detections.

No annotation loading is performed here. This is a greedy, budget-aware
baseline, not a claim of an optimal solution or a challenge benchmark score.
"""
from __future__ import annotations
from collections import Counter
from typing import Any
import math


def _valid_duration(duration: float, ratio: float, max_segments: int) -> None:
    if not math.isfinite(duration) or duration <= 0 or duration > 3600:
        raise ValueError('Invalid video duration')
    if not math.isfinite(ratio) or ratio <= 0 or ratio > 0.30:
        raise ValueError('Ratio must be in (0, 0.30]')
    if not isinstance(max_segments, int) or not (1 <= max_segments <= 100):
        raise ValueError('Invalid max segments')


def _free_pieces(start: float, end: float, used: list[dict]) -> list[tuple[float, float]]:
    pieces = [(start, end)]
    for r in sorted(used, key=lambda q:q['start']):
        lo,hi = float(r['start']),float(r['end'])
        later=[]
        for a,b in pieces:
            if hi <= a or lo >= b:
                later.append((a,b))
            else:
                if lo-a >= .125: later.append((a,min(lo,b)))
                if b-hi >= .125: later.append((max(hi,a),b))
        pieces=later
    return pieces


def select_epic_highlights(predictions: list[dict[str, Any]], duration: float,
                            ratio: float=.15, max_segments: int=30) -> dict[str, Any]:
    """Select high-confidence, diverse EPIC action intervals in <ratio> of source duration.

    Input requires already validated EPIC class IDs; it cannot be built from
    annotation GT, and caller must enforce the model-output provenance gate.
    """
    _valid_duration(duration,ratio,max_segments)
    budget=duration*ratio
    events=[]
    for i,r in enumerate(predictions):
        try:
            start,end,confidence=(float(r[k]) for k in ('start','end','confidence'))
            verb,noun=int(r['verb_class']),int(r['noun_class'])
        except (KeyError,ValueError,TypeError) as exc:
            raise ValueError(f'Malformed predicted event {i}') from exc
        if not (0 <= start < end <= duration + .002 and math.isfinite(end) and
                math.isfinite(start) and math.isfinite(confidence) and 0 <= confidence <= 1
                and verb >= 0 and noun >= 0):
            raise ValueError(f'Invalid predicted event {i}')
        events.append({'start':max(0,start),'end':min(duration,end),'confidence':confidence,
                       'pair':(verb,noun)})
    frequencies=Counter(e['pair'] for e in events)
    # Pair uniqueness wins before repeated occurrences; confidence refines ranking.
    events.sort(key=lambda e:(-round(.65*e['confidence'] + .35 / frequencies[e['pair']],8),e['start'],e['pair']))
    chosen=[]; chosen_pairs=set(); remaining=budget
    for e in events:
        if len(chosen)>=max_segments or remaining < .125: break
        # Non-overlap and duration safety, even with heavily overlapping detections.
        pieces=_free_pieces(e['start'],e['end'],chosen)
        pieces.sort(key=lambda p:(-(p[1]-p[0]),p[0]))
        for a,b in pieces:
            if remaining < .125 or len(chosen)>=max_segments:break
            length=min(b-a, remaining)
            if length < .125: continue
            importance=round(.65*e['confidence']+.35/frequencies[e['pair']],6)
            chosen.append({'start':a,'end':a+length,'importance':importance,
                           'verb_class':e['pair'][0],'noun_class':e['pair'][1]})
            chosen_pairs.add(e['pair'])
            remaining-=length
            # One piece of an event; do not select every fragment of same event.
            break
    chosen.sort(key=lambda e:(e['start'],e['end']))
    # Round only after selection, conservatively rounding the endpoint down.
    public=[{'start':round(s['start'],4),'end':round(s['end'],4),
             'importance':s['importance']} for s in chosen]
    if any(s['end']<=s['start'] for s in public):
        raise ValueError('Time resolution collapsed a selected segment')
    if any(a['end'] > b['start']+1e-6 for a,b in zip(public,public[1:])):
        raise ValueError('Highlight overlaps after rounding')
    total=sum(s['end']-s['start'] for s in public)
    if total > budget+0.0002:raise ValueError('Budget exceeded after rounding')
    return {'highlights':public,'selected_seconds':round(total,4),
            'budget_seconds':round(budget,4),'ratio_used':round(total/duration,7),
            'selected_model_pair_count':len(chosen_pairs),
            'detected_model_pair_count':len(frequencies),'event_count':len(events),
            'selection_kind':'PREDICTED_EPIC_EVENTS_GREEDY_NOT_OFFICIAL_EVALUATION'}
