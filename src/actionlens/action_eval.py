"""Simple deterministic class-aware temporal AP evaluator for external predictions.

This is a transparent internal diagnostic, not the organizer's full scoring
implementation. Requires model-generated predictions; GT never used to fill them.
"""
from __future__ import annotations
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any
from .epic_actions import Action, interval_overlap


def validate_predictions(items: list[dict], *, video_id: str, duration: float) -> list[dict[str,Any]]:
    seen=set();out=[]
    for i,raw in enumerate(items):
        if not isinstance(raw,dict):raise ValueError(f'Prediction {i} is not an object')
        required={'verb_class','noun_class','start','end','confidence'}
        if not required.issubset(raw):raise ValueError(f'Prediction {i} missing {sorted(required-set(raw))}')
        if raw.get('video_id',video_id)!=video_id: raise ValueError('Prediction video ID mismatch')
        try:
            vi,ni = int(raw['verb_class']),int(raw['noun_class'])
            start,end,conf=map(float,(raw['start'],raw['end'],raw['confidence']))
        except (TypeError,ValueError) as exc:raise ValueError(f'Prediction {i} type mismatch') from exc
        if not (vi>=0 and ni>=0 and math.isfinite(start) and math.isfinite(end) and
                math.isfinite(conf) and 0<=start<end<=duration+0.002 and 0<=conf<=1):
            raise ValueError(f'Invalid values in prediction {i}')
        rec={'video_id':video_id,'verb_class':vi,'noun_class':ni,'start':start,'end':end,'confidence':conf}
        key=(vi,ni,start,end)
        if key in seen: raise ValueError('Duplicate predicted interval')
        seen.add(key);out.append(rec)
    return out


def temporal_iou(a: tuple[float,float], b: tuple[float,float]) -> float:
    inter=interval_overlap(a,b)
    union=(a[1]-a[0])+(b[1]-b[0])-inter
    return inter/union if union>0 else 0.


def _average_precision(precision: list[float],recall: list[float]) -> float:
    # All-points interpolated precision envelope, VOC/COCO-style integral.
    mrec=[0.]+recall+[1.]
    mpre=[0.]+precision+[0.]
    for i in range(len(mpre)-2,-1,-1):mpre[i]=max(mpre[i],mpre[i+1])
    return sum((mrec[i]-mrec[i-1])*mpre[i] for i in range(1,len(mrec)) if mrec[i]!=mrec[i-1])


def detection_metrics(groundtruth: list[Action], predictions: list[dict],
                      thresholds: tuple[float,...]=(0.1,0.2,0.3,0.4,0.5)) -> dict[str,Any]:
    if not groundtruth:raise ValueError('Cannot evaluate empty ground truth')
    keys=sorted({(a.verb_class,a.noun_class) for a in groundtruth})
    pairs=defaultdict(list)
    for a in groundtruth:pairs[(a.verb_class,a.noun_class)].append(a)
    detections=defaultdict(list)
    for p in predictions:detections[(p['verb_class'],p['noun_class'])].append(p)
    output=[]
    for threshold in thresholds:
        if not 0<threshold<=1:raise ValueError('Invalid IoU threshold')
        class_aps=[]
        all_tp=0;all_fp=0
        for pair in keys:
            gt=pairs[pair];pr=sorted(detections[pair],key=lambda p:(-p['confidence'],p['start'],p['end']))
            assigned=set();tp=0;fp=0;precision=[];recall=[]
            for pred in pr:
                ranked=sorted(((temporal_iou((pred['start'],pred['end']),(a.start,a.end)),i) for i,a in enumerate(gt)
                               if i not in assigned),reverse=True)
                if ranked and ranked[0][0]+1e-9>=threshold:
                    assigned.add(ranked[0][1]);tp+=1
                else:fp+=1
                precision.append(tp/(tp+fp));recall.append(tp/len(gt))
            class_aps.append(_average_precision(precision,recall))
            all_tp+=tp;all_fp+=fp
        all_fp+=sum(len(items) for key,items in detections.items() if key not in pairs)
        output.append({'tiou':threshold,'mAP_including_zero_hit_gt_classes':round(sum(class_aps)/len(keys),6),
                       'true_positives':all_tp,'false_positives':all_fp,
                       'ground_truth_instances':len(groundtruth)})
    return {'metric_type':'INTERNAL_CLASS_AWARE_TEMPORAL_MAP_NOT_OFFICIAL_CHALLENGE_SCORE',
            'ground_truth_pair_classes':len(keys),'prediction_count':len(predictions),
            'mean_map':round(sum(row['mAP_including_zero_hit_gt_classes'] for row in output)/len(output),6),
            'threshold_metrics':output,'note':'Single-video macro AP over GT verb-noun pairs; different from organizer dataset-wide mAP.'}


def load_predictions(path: Path,video_id: str,duration:float) -> list[dict]:
    if not path.is_file():raise FileNotFoundError(path)
    result=[]
    with path.open('r',encoding='utf-8-sig') as fh:
        for line_no,line in enumerate(fh,1):
            if not line.strip():continue
            obj=json.loads(line)
            if not isinstance(obj,dict):raise ValueError(f'JSONL line {line_no} is not an object')
            result.append(obj)
    return validate_predictions(result,video_id=video_id,duration=duration)
