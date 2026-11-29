"""ActionLens v0.12: strictly model-only, frozen temporal post-processing trials.

This source NEVER reads ground truth. It does not modify TSM weights, the model
prediction JSON, or the accepted v0.9 highlights. Candidates are predefined,
not optimized against the repeatedly inspected P01_11 validation video.
No proposal is a learned temporal detection model or calibrated probability.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any

from .epic_selection_v090 import validate_full_windows
from .performance_v110 import _validated_topk
from .action_eval import validate_predictions


class TemporalRefinementError(ValueError):
    pass


@dataclass(frozen=True)
class FrozenPreset:
    name: str
    grid_seconds: float
    minimum_joint_score: float
    minimum_margin: float
    minimum_duration: float
    min_support: int


# Predefined before validation evaluation. No automatic winner is selected.
FROZEN_PRESETS = (
    FrozenPreset('V120_RECALL_TOP5_CONSENSUS', 1.0, 0.14, 0.025, 1.0, 1),
    FrozenPreset('V120_PRECISION_TOP5_CONSENSUS', 1.0, 0.30, 0.10, 2.0, 2),
)
PRESET_IDS = tuple(p.name for p in FROZEN_PRESETS)


def _valid_report(report: dict) -> tuple[list[dict], float, str]:
    rows, duration, complete = validate_full_windows(report)
    if not complete:
        raise TemporalRefinementError('A complete EPIC TSM inference report is required')
    raw = report['raw_windows']
    _validated_topk(raw)
    video_id = rows[0]['video_id']
    if any(w['video_id'] != video_id for w in raw):
        raise TemporalRefinementError('Mixed video IDs')
    return raw, duration, video_id


def temporal_consensus(report: dict, preset: FrozenPreset) -> dict[str, Any]:
    """Non-oracle top-5 window fusion with overlap-centered weights.

    The winner is chosen separately in each fixed time cell and contiguous
    confident cells are merged. Uncertain cells are abstentions, not negative
    examples. The endpoints are grid approximations, not calibrated boundaries.
    """
    if preset not in FROZEN_PRESETS:
        raise TemporalRefinementError('Only preregistered v0.12 presets may run')
    raw, duration, video_id = _valid_report(report)
    bins=[]
    grid=preset.grid_seconds
    for i in range(math.ceil(duration/grid)):
        a=round(i*grid,8); b=min(duration,round((i+1)*grid,8));center=(a+b)/2
        scores=defaultdict(float);weight_sum=0.;support=0
        for w in raw:
            start=float(w['window_start']);end=float(w['window_end'])
            if start <= center < end:
                half=max((end-start)/2,1e-6)
                proximity=max(0.,1.-abs(center-(start+end)/2)/half)
                weight=.35+.65*proximity
                weight_sum+=weight;support+=1
                for entry in w['top5']:
                    scores[(entry['verb_class'],entry['noun_class'])]+=weight*float(entry['confidence'])
        if not weight_sum:
            raise TemporalRefinementError(f'Incomplete temporal window coverage near {center}')
        sorted_scores=sorted(((pair,value/weight_sum) for pair,value in scores.items()),
                             key=lambda row:(-row[1],row[0]))
        best,p=sorted_scores[0]
        second=sorted_scores[1][1] if len(sorted_scores)>1 else 0.
        margin=p-second
        accepted=(p+1e-12>=preset.minimum_joint_score and
                  margin+1e-12>=preset.minimum_margin and
                  support>=preset.min_support)
        bins.append({'start':round(a,6),'end':round(b,6),
                     'pair':list(best) if accepted else None,
                     'top1_pair':list(best),'score':round(p,8),
                     'margin':round(margin,8),'support':support,
                     'abstain':not accepted})
    events=[];i=0
    while i<len(bins):
        first=bins[i];pair=first['pair']
        if pair is None:
            i+=1;continue
        j=i+1
        while j<len(bins) and bins[j]['pair']==pair:j+=1
        a=first['start'];b=bins[j-1]['end']
        if b-a+1e-8>=preset.minimum_duration:
            score=sum((r['end']-r['start'])*r['score'] for r in bins[i:j])/(b-a)
            events.append({'video_id':video_id,'verb_class':pair[0],'noun_class':pair[1],
                           'start':a,'end':b,'confidence':round(score,8)})
        i=j
    events=validate_predictions(events,video_id=video_id,duration=duration)
    uncertain=sum(r['end']-r['start'] for r in bins if r['abstain'])
    return {'release':'0.12.0',
            'status':'FIXED_MODEL_ONLY_TEMPORAL_EXPERIMENT_NOT_MODEL_TRAINING',
            'video_id':video_id,'checkpoint_sha256':report['model']['checkpoint_sha256'],
            'preset':preset.name,'preset_parameters':preset.__dict__,
            'model_window_count':len(raw),'video_duration_seconds':duration,
            'event_count':len(events),'abstained_seconds':round(uncertain,6),
            'abstained_fraction':round(uncertain/duration,6),
            'candidate_events':events,
            'notes':['No ground-truth or organizer labels used in construction',
                     'Clip top-5 scores are not calibrated event probabilities',
                     'The time grid cannot guarantee true action boundaries',
                     'Candidates are not selected based on this video evaluation']}


def all_presets(report:dict)->dict[str,dict]:
    return {preset.name:temporal_consensus(report,preset) for preset in FROZEN_PRESETS}
