"""EPIC-KITCHENS-100 annotations and honest diagnostic evaluation (no model predictions).

Only the exact EPIC_100_train.csv/EPIC_100_validation.csv split may be treated
as annotated action data. Ground truth must never be presented as inference.
Standard library only, designed for the verified Python 3.12 dataset environment.
"""
from __future__ import annotations

import ast
import csv
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
from typing import Any

from .foundation import parse_hhmmss, valid_video_id


@dataclass(frozen=True)
class Action:
    video_id: str
    narration_id: str
    start: float
    end: float
    verb: str
    noun: str
    verb_class: int
    noun_class: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_class_map(path: Path) -> dict[int, dict[str, Any]]:
    """Read official four-column EPIC id/key/instances/category class lists."""
    if not path.is_file():
        raise FileNotFoundError(f'Missing EPIC class file: {path}')
    result = {}
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'id', 'key', 'instances', 'category'}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f'Invalid EPIC class columns in {path.name}; expected {sorted(required)}')
        for row in reader:
            class_id = int(row['id'])
            key = row['key'].strip()
            if class_id < 0 or not key or class_id in result:
                raise ValueError(f'Invalid/duplicate class ID: {class_id}')
            instances = ast.literal_eval(row['instances'])
            if not isinstance(instances, list) or not instances or not all(isinstance(x, str) for x in instances):
                raise ValueError(f'Invalid class instances for {key}')
            if key not in instances:
                raise ValueError(f'Key missing from own class instances: {key}')
            result[class_id] = {'id': class_id, 'key': key,
                                'instances': instances, 'category': row['category'].strip()}
    return result


def read_actions(path: Path, video_id: str | None = None) -> list[Action]:
    """Strict annotation parser. Fail rather than silently discarding corrupt labels."""
    if video_id and not valid_video_id(video_id):
        raise ValueError('Invalid EPIC video_id')
    if not path.is_file():
        raise FileNotFoundError(f'Missing annotations: {path}')
    out=[]
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        reader=csv.DictReader(stream)
        required={'video_id','narration_id','start_timestamp','stop_timestamp',
                  'verb','noun','verb_class','noun_class'}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError('This EPIC CSV lacks action labels; do not use timestamp-only test CSV as GT')
        for line, row in enumerate(reader, 2):
            current = (row.get('video_id') or '').strip()
            if video_id and current != video_id:
                continue
            if not valid_video_id(current):
                raise ValueError(f'Invalid video ID at annotation line {line}: {current!r}')
            try:
                start,end = parse_hhmmss(row['start_timestamp']), parse_hhmmss(row['stop_timestamp'])
                verb_id, noun_id = int(row['verb_class']), int(row['noun_class'])
                verb, noun = row['verb'].strip(), row['noun'].strip()
                narr_id = row['narration_id'].strip()
                if not (0 <= start < end and verb_id >= 0 and noun_id >= 0 and verb and noun and narr_id):
                    raise ValueError('Invalid action values')
                out.append(Action(current,narr_id,start,end,verb,noun,verb_id,noun_id))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f'Bad action at CSV line {line}: {exc}') from exc
    out.sort(key=lambda a: (a.video_id,a.start,a.end,a.narration_id))
    return out


def validate_action_classes(actions: list[Action], verbs: dict[int,dict], nouns: dict[int,dict]) -> None:
    for a in actions:
        if a.verb_class not in verbs or a.noun_class not in nouns:
            raise ValueError(f'Unknown EPIC class id in {a.narration_id}')
        # EPIC verb/noun values may use an alias in instances rather than key
        if a.verb not in verbs[a.verb_class]['instances']:
            raise ValueError(f'Verb string/id mismatch in {a.narration_id}: {a.verb}')
        if a.noun not in nouns[a.noun_class]['instances']:
            raise ValueError(f'Noun string/id mismatch in {a.narration_id}: {a.noun}')


def safe_intervals(highlights: list[dict], duration: float) -> list[tuple[float,float]]:
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid source video duration')
    spans=[]
    for row in highlights:
        try:
            start,end=float(row['start']),float(row['end'])
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError('Invalid highlight interval') from exc
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration + 0.002):
            raise ValueError(f'Highlight outside video: {start}, {end}')
        spans.append((start,end))
    spans.sort()
    if any(a[1] > b[0] + 1e-5 for a,b in zip(spans,spans[1:])):
        raise ValueError('Overlapping highlight intervals')
    return spans


def interval_overlap(a: tuple[float,float], b: tuple[float,float]) -> float:
    return max(0.0,min(a[1],b[1])-max(a[0],b[0]))


def annotation_coverage(actions: list[Action], highlights: list[dict], duration: float,
                        min_overlap_ratio: float = 0.1) -> dict[str, Any]:
    """Measures overlap with GT actions, *not* detection AP or highlight F1.

    Each GT instance is covered if the selected intervals overlap at least the
    specified fraction of that GT interval. Distinct pairs use class IDs.
    This is an internal diagnostic, not an official challenge metric.
    """
    if not 0 < min_overlap_ratio <= 1:
        raise ValueError('Invalid overlap threshold')
    spans=safe_intervals(highlights,duration)
    if any(a.end > duration+0.25 for a in actions):
        raise ValueError('Annotations extend past probed media duration; check source matching')
    hit=[]
    per=[]
    for a in actions:
        intersection=sum(interval_overlap((a.start,a.end),span) for span in spans)
        portion=min(1.,intersection/(a.end-a.start))
        covered=portion+1e-10>=min_overlap_ratio
        hit.append(covered)
        per.append({'narration_id':a.narration_id,'start':a.start,'end':a.end,
                    'verb':a.verb,'noun':a.noun,'verb_class':a.verb_class,
                    'noun_class':a.noun_class,'fraction_covered':round(portion,6),
                    'covered':covered})
    pairs={(a.verb_class,a.noun_class) for a in actions}
    hit_pairs={(a.verb_class,a.noun_class) for a, covered in zip(actions,hit) if covered}
    used=sum(b-a for a,b in spans)
    return {'metric_type':'GT_HIGHLIGHT_OVERLAP_DIAGNOSTIC_NOT_MODEL_ACCURACY',
            'min_overlap_fraction':min_overlap_ratio,'gt_action_count':len(actions),
            'covered_gt_actions':sum(hit),'gt_action_instance_coverage':round(sum(hit)/len(hit),6) if hit else None,
            'distinct_gt_verb_noun_pairs':len(pairs),'covered_distinct_gt_pairs':len(hit_pairs),
            'distinct_pair_coverage':round(len(hit_pairs)/len(pairs),6) if pairs else None,
            'selected_seconds':round(used,4),'selected_fraction':round(used/duration,6),
            'action_details':per}


def run_baseline_diagnostic(root: Path, video_id: str, baseline_json: Path,
                            duration: float, split: str = 'validation') -> dict[str, Any]:
    if split not in ('train','validation'):
        raise ValueError('Only labeled train/validation splits supported')
    folder=root/'datasets'/'epic_kitchens'/'annotations_source'
    actions=read_actions(folder/f'EPIC_100_{split}.csv',video_id)
    verbs=read_class_map(folder/'EPIC_100_verb_classes.csv')
    nouns=read_class_map(folder/'EPIC_100_noun_classes.csv')
    validate_action_classes(actions,verbs,nouns)
    raw=json.loads(baseline_json.read_text(encoding='utf-8'))
    if raw.get('video_id') != video_id:
        raise ValueError('Baseline JSON/video ID mismatch')
    result=annotation_coverage(actions,raw['highlights'],duration)
    return {'release':'0.4.0','video_id':video_id,'source_split':split,
            'source':'EPIC_KITCHENS_GROUND_TRUTH',
            'baseline_source':str(baseline_json),
            'warning':'Ground truth is used only to inspect the BASELINE selection. No ML actions predicted; not action mAP / official highlight F1.',
            'verb_class_count':len(verbs),'noun_class_count':len(nouns),
            'annotation_coverage':result}
