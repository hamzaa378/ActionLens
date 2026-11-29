"""Build timestamped action-window supervision manifests without decoding video.

Labels come from dataset ground truth; NEVER treat them as predicted actions.
The output split must remain the original split; no random leakage across videos.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any
import csv
import math
from .epic_actions import Action, interval_overlap


def make_action_windows(actions: list[Action], duration:float, *, window:float=4., stride:float=2.,
                        min_gt_coverage:float=.5) -> list[dict[str,Any]]:
    if not (0<duration<=86400 and 0<window<=duration and 0<stride<=window and 0<min_gt_coverage<=1):
        raise ValueError('Invalid window options')
    if not actions:raise ValueError('No ground truth actions for this video')
    video_id=actions[0].video_id
    if any(a.video_id!=video_id for a in actions):raise ValueError('Cannot combine videos in one window manifest')
    rows=[]
    start=0.
    while start<duration-1e-8:
        end=min(start+window,duration)
        if end-start<max(.2,window*.25):break
        overlaps=[(interval_overlap((start,end),(a.start,a.end)),a) for a in actions]
        overlaps=[(overlap,a) for overlap,a in overlaps if overlap>0]
        overlaps.sort(key=lambda x:(-x[0],x[1].start,x[1].narration_id))
        leader=overlaps[0][1] if overlaps and overlaps[0][0]/(end-start)>=min_gt_coverage else None
        rows.append({'video_id':video_id,'start':round(start,4),'end':round(end,4),
                     'label_source':'GROUND_TRUTH_WINDOW_ALIGNMENT',
                     'verb_class':leader.verb_class if leader else '',
                     'noun_class':leader.noun_class if leader else '',
                     'narration_id':leader.narration_id if leader else '',
                     'overlap_ratio':round(overlaps[0][0]/(end-start),6) if overlaps else 0.0,
                     'label_status':'GT_MATCH' if leader else 'UNLABELED_OR_BACKGROUND'})
        start+=stride
        if len(rows)>200000:raise ValueError('Too many windows')
    return rows


def write_window_csv(rows:list[dict],path:Path)->None:
    if not rows:raise ValueError('No windows')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
