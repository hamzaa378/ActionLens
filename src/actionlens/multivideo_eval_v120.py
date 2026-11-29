"""Participant-clustered comparative summary for frozen temporal candidates.

No per-window confidence intervals. This is a research diagnostic over distinct
videos/participants and not EPIC's official detection evaluator. Validation of
whether a video is really uninspected relies on protocol provenance supplied
by the researcher, which this code cannot independently prove.
"""
from __future__ import annotations
import math
import random
from collections import defaultdict
from statistics import mean

from .temporal_refinement_v120 import PRESET_IDS

METHODS=('V080_STRIDE_DERIVED_EVENTS',)+PRESET_IDS

class MultiVideoProtocolError(ValueError):pass


def verify_manifest(manifest:dict)->list[dict]:
    if not isinstance(manifest,dict) or manifest.get('protocol')!='ACTIONLENS_V120_PREDECLARED_TEMPORAL_PRESETS':
        raise MultiVideoProtocolError('Unknown or absent locked protocol ID')
    if manifest.get('frozen_before_scoring') is not True:
        raise MultiVideoProtocolError('Protocol must be explicitly locked before scoring')
    if manifest.get('selection_rule')!='NO_AUTOMATIC_PRESET_SELECTION':
        raise MultiVideoProtocolError('Method selection from these results is prohibited')
    records=manifest.get('videos')
    if not isinstance(records,list) or len(records)<5:
        raise MultiVideoProtocolError('At least five distinct videos required for the cross-video comparison')
    ids=set();group_ids=set();checked=[]
    for i,r in enumerate(records):
        if not isinstance(r,dict):raise MultiVideoProtocolError('Invalid manifest video record')
        video_id=r.get('video_id');participant=r.get('participant_id');status=r.get('inspection_status')
        if not isinstance(video_id,str) or not video_id or video_id=='P01_11' or video_id in ids:
            raise MultiVideoProtocolError('Previously inspected or duplicate/missing video ID')
        if not isinstance(participant,str) or participant!=video_id.split('_')[0]:
            raise MultiVideoProtocolError('Participant must match video ID prefix')
        if status!='new_uninspected':
            raise MultiVideoProtocolError('Every evaluation video must be declared new_uninspected')
        if any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_' for c in video_id):
            raise MultiVideoProtocolError('Unsafe video ID')
        ids.add(video_id);group_ids.add(participant);checked.append({'video_id':video_id,'participant_id':participant})
    if len(group_ids)<5:
        raise MultiVideoProtocolError('At least five independent participant groups required')
    training=manifest.get('training_participant_ids')
    if not isinstance(training,list) or not training or not all(isinstance(x,str) and x for x in training):
        raise MultiVideoProtocolError('Must provide and document training participant IDs')
    if len(set(training))!=len(training) or set(training)&group_ids:
        raise MultiVideoProtocolError('Training/evaluation participant overlap or duplicates')
    return checked


def aggregate_per_video(manifest:dict,metrics:list[dict],*,seed:int=120,bootstrap_repetitions:int=1000)->dict:
    """Cluster bootstrap by participant; all frozen methods compared on same videos.

    `metrics` rows contain per-video internal mAP. No threshold tuning, no
    artificially independent windows, no selection of a winning method.
    """
    verified=verify_manifest(manifest)
    allowed={r['video_id']:r['participant_id'] for r in verified}
    if not isinstance(metrics,list) or {r.get('video_id') for r in metrics if isinstance(r,dict)}!=set(allowed) or len(metrics)!=len(allowed):
        raise MultiVideoProtocolError('Missing, duplicate, or unexpected per-video metrics')
    if not isinstance(bootstrap_repetitions,int) or not 200<=bootstrap_repetitions<=10000:
        raise MultiVideoProtocolError('Invalid fixed bootstrap repetition count')
    groups=defaultdict(list)
    for r in metrics:
        v=r['video_id'];s=r.get('methods')
        if not isinstance(s,dict) or set(s)!=set(METHODS):
            raise MultiVideoProtocolError(f'Incomplete method metrics for {v}')
        for key,value in s.items():
            if (not isinstance(value,(int,float)) or isinstance(value,bool)
                    or not math.isfinite(float(value)) or not 0<=value<=1):
                raise MultiVideoProtocolError('Invalid mAP result')
        groups[allowed[v]].append({k:float(s[k]) for k in METHODS})
    group_keys=sorted(groups)
    observed={k:mean(r['methods'][k] for r in metrics) for k in METHODS}
    diffs={k:observed[k]-observed[METHODS[0]] for k in METHODS[1:]}
    rng=random.Random(seed)
    boot={key:[] for key in METHODS[1:]}
    for _ in range(bootstrap_repetitions):
        # Cluster resample entire participant groups, not correlated windows.
        draw=[rng.choice(group_keys) for j in group_keys]
        rows=[r for g in draw for r in groups[g]]
        for method in boot:
            boot[method].append(mean(r[method]-r[METHODS[0]] for r in rows))
    def percentile(values,rate):
        xs=sorted(values);position=(len(xs)-1)*rate;lo=int(position);hi=min(len(xs)-1,lo+1)
        return round(xs[lo]+(xs[hi]-xs[lo])*(position-lo),6)
    return {'release':'0.12.0','status':'PARTICIPANT_CLUSTERED_EXPLORATORY_VIDEO_MACRO_NOT_OFFICIAL_MAP',
      'video_count':len(metrics),'participant_groups':len(groups),
      'averaged_internal_map_by_method':{k:round(v,6) for k,v in observed.items()},
      'paired_delta_against_baseline':{k:round(v,6) for k,v in diffs.items()},
      'clustered_95pct_percentile_intervals':{k:[percentile(v,.025),percentile(v,.975)] for k,v in boot.items()},
      'bootstrap_repetitions':bootstrap_repetitions,'seed':seed,
      'selected_method':None,'winner_selection_prohibited':True,
      'notes':['Researcher-supplied inspection_status and training participant IDs are not independently authenticated',
               'Internal per-video AP is not the official pooled EPIC detection mAP',
               'Only frozen fixed methods are compared; do not optimize them on test results',
               'Video/participant bootstrap intervals do not account for dataset selection bias']}
