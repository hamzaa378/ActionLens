"""Read-only v0.9.1 evidence audit. No annotations are read or used in selection.

An older v0.6 importer summary is deliberately not accepted as evidence of a
completed v0.9 end-to-end run, even if it contains legitimate model detections.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .epic_selection_v090 import validate_full_windows, select_epic_diverse
from .epic_bridge import load_epic_model_predictions
from .epic_tsm_v080 import sha256_file
from .epic_actions import read_class_map, safe_intervals


class EvidenceError(ValueError):
    pass


def _read(path: Path) -> dict:
    item = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(item, dict):
        raise EvidenceError(f'Not a JSON object: {path}')
    return item


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root: Path, *, video_id: str = 'P01_11', require_complete: bool = False,
          verify_movie: bool = False) -> dict[str, Any]:
    """Cross-check a chain of generated files against each other and local weights.

    This is an artifact consistency audit, not a substitute for independently
    verifying that the original GPU run actually took place.
    """
    prediction = root / f'outputs/v080_epic_tsm/{video_id}_tsm_windows.json'
    summary = root / f'outputs/v090_epic_highlights/{video_id}_epic_highlights.json'
    diagnostics = root / f'outputs/v090_epic_highlights/{video_id}_epic_highlights_diagnostics.json'
    movie = root / f'outputs/v090_epic_highlights/{video_id}_epic_highlights.mp4'
    evaluation = root / f'reports/v090/{video_id}_posthoc_comparison.json'
    checkpoint = root / 'weights/epic100/tsm_rgb.ckpt'
    required = (prediction, summary, diagnostics, checkpoint)
    missing = [str(p.relative_to(root)) for p in required if not p.is_file()]
    out: dict[str, Any] = {
        'release': '0.9.1', 'video_id': video_id,
        'status': 'PENDING_V090_SELECTION' if missing else 'AUDIT_IN_PROGRESS',
        'missing': missing,
        'legacy_import_is_not_v090_evidence': True,
        'ground_truth_used_for_selection': False,
        'note': 'Self-consistency only; not organizer action mAP, video-label accuracy, or FPVSum F1.',
    }
    if missing:
        if require_complete:
            raise EvidenceError('Cannot audit: '+', '.join(missing))
        return out

    raw = _read(prediction)
    rows, duration, full = validate_full_windows(raw)
    if not full or rows[0]['video_id'] != video_id:
        raise EvidenceError('Incomplete or mismatched EPIC predictions')
    checkpoint_hash = sha256_file(checkpoint)
    if raw['model']['checkpoint_sha256'] != checkpoint_hash:
        raise EvidenceError('Actual local checkpoint hash does not match inference report')
    events, provenance = load_epic_model_predictions(
        prediction.with_name(f'{video_id}_tsm_detections.jsonl'), video_id=video_id,
        duration=duration, checkpoint_sha256=checkpoint_hash,
        model_name=raw['model']['model_name'])
    if events != raw.get('event_predictions'):
        raise EvidenceError('JSONL detections do not agree with model report')

    s = _read(summary)
    d = _read(diagnostics)
    if s.get('video_id') != video_id or s.get('label') != 'UNKNOWN_VIDEO_CATEGORY':
        raise EvidenceError('Unexpected or unsupported video label; official video classifier not yet available')
    if d.get('release') != '0.9.0' or d.get('status') != 'EPIC_TSM_FULL_MODEL_SELECTION_NOT_CHALLENGE_READY':
        raise EvidenceError('Summary diagnostics are not from the v0.9 EPIC pipeline')
    if d.get('model_report_sha256') != _digest(prediction):
        raise EvidenceError('Summary diagnostics point to different model predictions')
    if d.get('checkpoint_sha256') != checkpoint_hash or d.get('model_window_count') != len(rows):
        raise EvidenceError('Checkpoint or temporal coverage mismatch in summary')
    selection_meta = d.get('selection')
    if not isinstance(selection_meta, dict):
        raise EvidenceError('Missing v0.9 selection diagnostics')
    reserve = selection_meta.get('export_timing_reserve_seconds')
    if not isinstance(reserve, (int, float)) or not 0 <= reserve < .15*duration:
        raise EvidenceError('Invalid v0.9 selection timing reserve')
    recomputed = select_epic_diverse(raw, reserve_seconds=float(reserve))
    if s.get('highlights') != recomputed['highlights']:
        raise EvidenceError('Summary highlights do not match deterministic model-only selection')
    if any(selection_meta.get(k) != v for k, v in recomputed.items() if k != 'highlights'):
        raise EvidenceError('Selection diagnostics do not match deterministic results')
    folder = root / 'datasets/epic_kitchens/annotations_source'
    verbs = read_class_map(folder/'EPIC_100_verb_classes.csv')
    nouns = read_class_map(folder/'EPIC_100_noun_classes.csv')
    if len(verbs) != 97 or len(nouns) != 300:
        raise EvidenceError('EPIC class mappings are incomplete')
    generated_actions = [
        {'verb':verbs[e['verb_class']]['key'], 'noun':nouns[e['noun_class']]['key'],
         'start':round(e['start'],4), 'end':round(e['end'],4)} for e in events]
    if s.get('actions') != generated_actions:
        raise EvidenceError('Summary actions are not the model-generated detections')
    intervals = safe_intervals(s['highlights'], duration)
    selected_sec = sum(b-a for a,b in intervals)
    if selected_sec > .15*duration + .0002:
        raise EvidenceError('Selected segments exceed 15 percent budget')

    out.update({
        'status': 'MODEL_OUTPUT_AND_SELECTION_MATCHED',
        'source_windows': len(rows), 'predicted_actions': len(events),
        'source_model_report_sha256': _digest(prediction),
        'checkpoint_sha256': checkpoint_hash,
        'detection_file_sha256': provenance['imported_file_sha256'],
        'selected_seconds': round(selected_sec,4),
        'video_budget_seconds': round(duration*.15,4),
        'video_label_status': 'UNIMPLEMENTED_UNKNOWN_VIDEO_CATEGORY',
        'temporal_localization_status': 'APPROXIMATE_STRIDE_BOUNDARIES',
        'movie_verified': False, 'comparison_verified': False,
    })
    if evaluation.is_file():
        e = _read(evaluation)
        entries = e.get('comparison')
        if (e.get('status') != 'EXPLORATORY_POSTHOC_ONE_VIDEO_ONLY' or
            e.get('model_checkpoint_sha256') != checkpoint_hash or
            e.get('video_id') != video_id or not isinstance(entries,list)):
            raise EvidenceError('Post-hoc comparison metadata mismatch')
        v090 = [x for x in entries if x.get('system') == 'v090_epic_model']
        if len(v090)!=1 or abs(float(v090[0]['selected_seconds'])-selected_sec)>.001:
            raise EvidenceError('Post-hoc report does not match selected duration')
        out['comparison_verified'] = True
    elif require_complete:
        raise EvidenceError('Post-hoc comparison missing; run RUN_51')

    if movie.is_file() and verify_movie:
        from .video_probe import probe_video
        import shutil
        tool = shutil.which('ffprobe')
        if not tool:
            raise EvidenceError('FFprobe is required to inspect the rendered MP4')
        probe = probe_video(movie, tool)
        if probe.get('probe_status') != 'PROBED_UNVERIFIED':
            raise EvidenceError('Could not probe rendered MP4')
        if probe['duration_seconds'] > duration*.15 + .002:
            raise EvidenceError('Rendered MP4 exceeds 15 percent budget')
        recorded = d.get('encoded_probe')
        if not isinstance(recorded,dict) or abs(recorded.get('duration_seconds',-1)-probe['duration_seconds'])>.01:
            raise EvidenceError('Encoded diagnostics do not match MP4')
        if d.get('encoded_video') != str(movie):
            raise EvidenceError('Encoded diagnostics reference a different MP4')
        out['movie_verified'] = True
        out['encoded_seconds'] = probe['duration_seconds']
    elif require_complete:
        raise EvidenceError('Rendered MP4 missing or movie verification not enabled; run RUN_50')

    if require_complete:
        if not (out['movie_verified'] and out['comparison_verified']):
            raise EvidenceError('Full technical evidence requires model, selection, MP4 and comparison')
        out['status'] = 'COMPLETE_TECHNICAL_LINEAGE_VERIFIED_NOT_CHALLENGE_READY'
    elif out['movie_verified'] and out['comparison_verified']:
        out['status'] = 'COMPLETE_TECHNICAL_LINEAGE_VERIFIED_NOT_CHALLENGE_READY'
    return out
