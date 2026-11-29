"""ActionLens v0.14: participant-aware paired evaluation of a locked baseline/candidate.

This is an *internal* multi-video benchmark, not official pooled EPIC mAP.
No same-video tuning, pseudo held-out claims, or independent-window intervals.
"""
from __future__ import annotations
from collections import defaultdict
import math
import random
from statistics import mean

BASELINE='V080_STRIDE_DERIVED_EVENTS'
CANDIDATE='V140_FROZEN_TOP5_SEQUENCE_DP'
LOCKED_PROTOCOL='ACTIONLENS_V140_LOCKED_SEQUENCE_EVALUATION'

class BenchmarkProtocolError(ValueError):pass


def _finite_fraction(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and 0<=x<=1


def validate_locked_protocol(manifest:dict)->list[dict]:
    if not isinstance(manifest,dict) or manifest.get('protocol')!=LOCKED_PROTOCOL:
        raise BenchmarkProtocolError('Wrong or missing v0.14 protocol ID')
    if manifest.get('frozen_before_scoring') is not True or manifest.get('selection_rule')!='NO_AUTOMATIC_WINNER_SELECTION':
        raise BenchmarkProtocolError('Protocol not locked or invalid selection rule')
    if manifest.get('candidate_id')!=CANDIDATE or manifest.get('baseline_id')!=BASELINE:
        raise BenchmarkProtocolError('Candidate/baseline changed after protocol freeze')
    train=manifest.get('training_participant_ids')
    if not isinstance(train,list) or not train or len(train)!=len(set(train)) or not all(isinstance(x,str) and x for x in train):
        raise BenchmarkProtocolError('Training participants required')
    records=manifest.get('videos')
    if not isinstance(records,list) or len(records)<5:
        raise BenchmarkProtocolError('At least five separate videos required')
    known=set();participants=set()
    for rec in records:
        if not isinstance(rec,dict):raise BenchmarkProtocolError('Invalid video declaration')
        vid=rec.get('video_id');participant=rec.get('participant_id')
        if not isinstance(vid,str) or not isinstance(participant,str) or not vid or vid=='P01_11' or vid in known:
            raise BenchmarkProtocolError('Inspected, duplicated or missing video')
        if not all(c.isascii() and (c.isalnum() or c=='_') for c in vid) or vid.split('_')[0]!=participant:
            raise BenchmarkProtocolError('Video/participant ID mismatch')
        if rec.get('inspection_status')!='new_uninspected':
            raise BenchmarkProtocolError('All test videos must be declared uninspected')
        known.add(vid);participants.add(participant)
    if len(participants)<5 or participants.intersection(train):
        raise BenchmarkProtocolError('Participant groups not independent of training set')
    if manifest.get('predictions_locked_before_ground_truth') is not True:
        raise BenchmarkProtocolError('Predictions must be frozen before GT scoring')
    return records


def grouped_paired_summary(manifest:dict, per_video:list[dict], *,seed:int=140,replicates:int=2000)->dict:
    records=validate_locked_protocol(manifest)
    if not isinstance(seed,int) or not isinstance(replicates,int) or not 200<=replicates<=10000:
        raise BenchmarkProtocolError('Invalid predefined bootstrap parameters')
    expected={r['video_id']:r['participant_id'] for r in records}
    if not isinstance(per_video,list) or len(per_video)!=len(expected) or {r.get('video_id') for r in per_video if isinstance(r,dict)}!=set(expected):
        raise BenchmarkProtocolError('Missing or duplicated video metrics')
    rows_by_group=defaultdict(list)
    for item in per_video:
        if set(item.get('methods',{}))!={BASELINE,CANDIDATE}:
            raise BenchmarkProtocolError('Incomplete method scoring')
        for key in (BASELINE,CANDIDATE):
            metrics=item['methods'][key]
            if (not isinstance(metrics,dict) or not _finite_fraction(metrics.get('internal_map'))
                    or not _finite_fraction(metrics.get('midpoint_pair_agreement'))):
                raise BenchmarkProtocolError('Missing or invalid finite score')
        rows_by_group[expected[item['video_id']]].append(item)
    keys=sorted(rows_by_group)
    def obs(method,key):
        return mean(x['methods'][method][key] for x in per_video)
    by_metric={}
    rng=random.Random(seed)
    for measure in ('internal_map','midpoint_pair_agreement'):
        baseline=obs(BASELINE,measure);candidate=obs(CANDIDATE,measure)
        deltas=[]
        for _ in range(replicates):
            draw=[rng.choice(keys) for _ in keys]
            sampled=[x for g in draw for x in rows_by_group[g]]
            deltas.append(mean(r['methods'][CANDIDATE][measure]-r['methods'][BASELINE][measure] for r in sampled))
        deltas.sort()
        def q(f):
            v=(len(deltas)-1)*f;lo=int(v);hi=min(lo+1,len(deltas)-1)
            return round(deltas[lo]+(deltas[hi]-deltas[lo])*(v-lo),6)
        by_metric[measure]={'baseline_video_macro':round(baseline,6),
                            'candidate_video_macro':round(candidate,6),
                            'paired_delta':round(candidate-baseline,6),
                            'participant_clustered_95pct_percentile_interval':[q(.025),q(.975)]}
    return {'release':'0.14.0','status':'PARTICIPANT_CLUSTERED_RESEARCH_METRICS_NOT_OFFICIAL_EPIC',
            'number_videos':len(per_video),'participant_groups':len(keys),
            'metrics':by_metric,'bootstrap_seed':seed,'bootstrap_replicates':replicates,
            'winner_selected':False,'automatic_model_selection':False,
            'notes':['Manifest assertions about inspection history and training IDs require external verification',
                     'Pooled dataset-wide mAP is not the same as the average of per-video internal mAP',
                     'Bootstrap groups are participants, never overlapping video windows',
                     'Results do not prove causal performance improvements or video-label accuracy']}
