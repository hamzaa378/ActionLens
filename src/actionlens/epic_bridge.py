"""Strict interface for real EPIC-model detections exported by an independent model.

This module NEVER reads ground-truth annotations to construct predicted labels.
Importing offline prediction JSONL is not itself proof of a working EPIC model;
provenance and source separation are explicitly recorded.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
from .action_eval import validate_predictions
from .epic_actions import read_class_map
from .action_selection import select_epic_highlights


class PredictionProvenanceError(ValueError):
    pass


def load_epic_model_predictions(path:Path, *, video_id:str,duration:float,
                                 checkpoint_sha256:str, model_name:str) -> tuple[list[dict],dict]:
    """Expected JSONL: one model-detected action per line, with required class IDs/times/confidence.

    A sidecar must certify that the detection timestamps were independent of
    EPIC validation annotations. This is self-reported provenance, not proof.
    """
    if not path.is_file():raise FileNotFoundError(path)
    if not (len(checkpoint_sha256)==64 and all(c in '0123456789abcdef' for c in checkpoint_sha256.lower())):
        raise PredictionProvenanceError('A 64-character checkpoint SHA256 is required')
    if not model_name.strip() or len(model_name)>128:raise PredictionProvenanceError('Invalid model identifier')
    sidecar=path.with_suffix(path.suffix+'.provenance.json')
    if not sidecar.is_file():raise PredictionProvenanceError('Missing independent model-output provenance sidecar')
    provenance=json.loads(sidecar.read_text(encoding='utf-8-sig'))
    if provenance.get('source_kind') != 'MODEL_GENERATED_EPIC_100' or provenance.get('video_id') != video_id:
        raise PredictionProvenanceError('Model-output provenance does not match video')
    if provenance.get('time_source') != 'MODEL_PREDICTED_INDEPENDENT_OF_ANNOTATION_BOUNDARIES':
        raise PredictionProvenanceError('Annotation-derived timestamps are not allowed as detections')
    if provenance.get('checkpoint_sha256','').lower()!=checkpoint_sha256.lower():
        raise PredictionProvenanceError('Checkpoint hash/provenance mismatch')
    if provenance.get('model_name')!=model_name:
        raise PredictionProvenanceError('Model name/provenance mismatch')
    if any(x in str(path).lower().replace('\\','/') for x in ['/annotations_source/','/ground_truth/','_gt_windows.csv']):
        raise PredictionProvenanceError('Do not submit ground-truth annotation files as predictions')
    data=[]
    with path.open('r',encoding='utf-8-sig') as stream:
        for ln,line in enumerate(stream,1):
            if not line.strip():continue
            obj=json.loads(line)
            if not isinstance(obj,dict):raise ValueError(f'JSONL row {ln} is not a mapping')
            data.append(obj)
    checked=validate_predictions(data,video_id=video_id,duration=duration)
    provenance['imported_file_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    provenance['prediction_count']=len(checked)
    provenance['note']='Provenance is a declared source contract, not independent verification of neural model inference.'
    return checked,provenance


def package_epic_predictions(predictions:list[dict],*,model_meta:dict,video_id:str,duration:float,
                             verb_classes:Path,noun_classes:Path,ratio:float=.15,
                             label:str='UNKNOWN') -> dict[str,Any]:
    checked=validate_predictions(predictions,video_id=video_id,duration=duration)
    verbs=read_class_map(verb_classes);nouns=read_class_map(noun_classes)
    for i,r in enumerate(checked):
        if r['verb_class'] not in verbs or r['noun_class'] not in nouns:
            raise ValueError(f'Predicted EPIC class ID outside official vocabulary in row {i}')
    selection=select_epic_highlights(checked,duration,ratio=ratio)
    output={'video_id':video_id,'label':label,
            'actions':[{'verb':verbs[p['verb_class']]['key'],
                        'noun':nouns[p['noun_class']]['key'],
                        'start':round(p['start'],4),'end':round(p['end'],4)} for p in checked],
            'highlights':selection['highlights']}
    diagnostic={'release':'0.6.0','status':'EXTERNAL_EPIC_MODEL_OUTPUT_IMPORT_NOT_INFERENCE_VERIFIED',
                'model':model_meta,'selection':{k:v for k,v in selection.items() if k!='highlights'},
                'warning':'A real EPIC model must produce these predictions independently of validation labels; importing JSONL alone cannot prove this. UNKNOWN video label is not challenge-ready.'}
    return {'output':output,'diagnostic':diagnostic}
