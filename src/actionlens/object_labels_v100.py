"""v0.10: EPIC model-predicted action-object names and caption-time mapping.

EPIC TSM outputs verb/noun *clip class predictions*, not image detections.
This module never creates bounding boxes or reads validation ground truth.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import io
import math
from typing import Any

from .epic_selection_v090 import validate_full_windows, EPICSelectionError
from .epic_actions import safe_intervals


class ObjectLabelError(ValueError):
    pass


def _label(vocab: dict, index: int) -> str:
    row = vocab.get(index)
    value = row.get('key') if isinstance(row, dict) else row
    if not isinstance(value, str) or not value.strip() or '\n' in value or '\r' in value:
        raise ObjectLabelError(f'Missing/invalid official class label {index}')
    return value.strip()


def build_object_index(report: dict, nouns: dict, highlights: list[dict]) -> dict[str, Any]:
    """Inventory every distinct top-1 *noun prediction*, not actual visible objects.

    The index records low-confidence predictions too, clearly marking the score
    as uncalibrated. This is deliberately separate from spatial detection.
    """
    windows, duration, full = validate_full_windows(report)
    if not full or set(nouns) != set(range(300)):
        raise ObjectLabelError('Complete predictions and all 300 official noun classes required')
    spans = safe_intervals(highlights, duration)
    observed: dict[int, list[dict]] = defaultdict(list)
    selected: dict[int, float] = defaultdict(float)
    for i, row in enumerate(windows):
        # Deduplicate temporal overlap by assigning each sampled window its
        # disjoint stride-derived cell; do not count overlapping windows twice.
        stop = windows[i + 1]['start'] if i + 1 < len(windows) else row['end']
        if stop <= row['start']:
            continue
        entry = {'start': row['start'], 'end': stop, 'confidence': row['confidence'],
                 'verb_class': row['verb_class']}
        observed[row['noun_class']].append(entry)
        selected[row['noun_class']] += sum(
            max(0., min(stop, b) - max(row['start'], a)) for a, b in spans)
    objects=[]
    for class_id, rows in observed.items():
        scores = [r['confidence'] for r in rows]
        objects.append({
            'noun_class': class_id,
            'object_label': _label(nouns, class_id),
            'top1_windows': len(rows),
            'approximate_top1_seconds': round(sum(r['end']-r['start'] for r in rows), 4),
            'seconds_overlapping_highlights': round(selected[class_id], 4),
            'first_source_second': round(min(r['start'] for r in rows), 4),
            'last_source_second': round(max(r['end'] for r in rows), 4),
            'mean_top1_score': round(sum(scores)/len(scores), 6),
            'max_top1_score': round(max(scores), 6),
            'low_score_window_count': sum(x < .40 for x in scores),
            'seen_in_highlights': selected[class_id] > 0.00001,
        })
    objects.sort(key=lambda obj: (-obj['top1_windows'], obj['object_label'], obj['noun_class']))
    return {
        'release': '0.10.0', 'video_id': windows[0]['video_id'],
        'status': 'EPIC_MODEL_NOUN_LABELS_NOT_OBJECT_DETECTION',
        'source_window_count': len(windows), 'distinct_top1_nouns': len(objects),
        'distinct_nouns_in_selected_highlights': sum(x['seen_in_highlights'] for x in objects),
        'all_predicted_nouns': objects,
        'spatial_bounding_boxes': None,
        'bounding_boxes_supported': False,
        'ground_truth_used': False,
        'caveats': [
            'Names are nouns associated with EPIC action predictions, NOT visually localized object detections.',
            'Each 2-second stride cell receives one top-1 noun; uncertain predictions are still listed.',
            'Softmax-like model scores are not calibrated object presence probabilities.',
            'A separate spatial detector is required before drawing bounding boxes.'
        ],
    }


def objects_csv(index: dict) -> str:
    out = io.StringIO(newline='')
    writer=csv.writer(out,lineterminator='\n')
    names=['noun_class','object_label','top1_windows','approximate_top1_seconds',
           'seconds_overlapping_highlights','first_source_second','last_source_second',
           'mean_top1_score','max_top1_score','low_score_window_count','seen_in_highlights']
    writer.writerow(names)
    for row in index['all_predicted_nouns']:
        writer.writerow([row[name] for name in names])
    return out.getvalue()


def _time_srt(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        raise ObjectLabelError('Invalid subtitle time')
    ms=int(round(seconds*1000))
    hours,remainder=divmod(ms,3600000)
    minutes,remainder=divmod(remainder,60000)
    sec,milli=divmod(remainder,1000)
    return f'{hours:02d}:{minutes:02d}:{sec:02d},{milli:03d}'


def build_highlight_captions(report: dict, highlights: list[dict],
                             verbs: dict, nouns: dict, *, min_seconds: float = .15,
                             min_model_score: float = .20) -> dict:
    """Project independent model-detected actions into concatenated highlight time.

    Does not claim frame-level bounding boxes or a time-precise action detector.
    Only model-derived event predictions receive a named caption.
    """
    windows, duration, full=validate_full_windows(report)
    if not full or set(verbs)!=set(range(97)) or set(nouns)!=set(range(300)):
        raise ObjectLabelError('Official EPIC class maps and complete inference required')
    spans=safe_intervals(highlights,duration)
    if not 0 < min_seconds < 1 or not 0 <= min_model_score <= 1:
        raise ObjectLabelError('Invalid caption thresholds')
    events=report.get('event_predictions')
    if not isinstance(events,list) or not events:
        raise ObjectLabelError('No independent model event predictions')
    validated=[]
    previous_start=0.0
    for e in events:
        try:
            a,b=float(e['start']),float(e['end'])
            verb,noun=e['verb_class'],e['noun_class']
            score=float(e['confidence'])
        except (KeyError,TypeError,ValueError) as exc:
            raise ObjectLabelError('Malformed model event') from exc
        if (not math.isfinite(a) or not math.isfinite(b) or
                a < previous_start-0.0002 or b<=a or b>duration+0.0002 or
                not math.isfinite(score) or not 0 <= score <= 1 or
                type(verb) is not int or type(noun) is not int or
                not 0<=verb<97 or not 0<=noun<300):
            raise ObjectLabelError('Invalid or overlapping model action intervals')
        previous_start=a
        validated.append([a,b,verb,noun,score])
    # The last few TSM windows have unequal lengths. The original predictor
    # can emit overlapping stride-derived events there; for captions only,
    # trim each earlier event at the following event's start. Do NOT change
    # the model's exported detections or claim learned boundaries.
    for index in range(len(validated)-1):
        validated[index][1]=min(validated[index][1],validated[index+1][0])
    captions=[]; offset=0.
    for source_start,source_end in spans:
        for a,b,verb,noun,score in validated:
            if b<=a or score < min_model_score:
                continue
            overlap_start=max(a,source_start)
            overlap_end=min(b,source_end)
            if overlap_end-overlap_start < min_seconds:
                continue
            output_start=offset+(overlap_start-source_start)
            output_end=offset+(overlap_end-source_start)
            text=f'Action: {_label(verbs,verb)} | Object: {_label(nouns,noun)}'
            captions.append({'start': round(output_start,4),'end':round(output_end,4),
                             'source_start':round(overlap_start,4),'source_end':round(overlap_end,4),
                             'verb_class':verb,'noun_class':noun,
                             'verb':_label(verbs,verb),'object':_label(nouns,noun),
                             'text':text, 'model_score':round(score,6),
                             'status':'MODEL_PREDICTED_EPIC_PAIR'})
        offset+=source_end-source_start
    for left,right in zip(captions,captions[1:]):
        if left['end']>right['start']+.0002:
            raise ObjectLabelError('Overlapping mapped subtitle cues')
    return {'release':'0.10.0','video_id':windows[0]['video_id'],
            'status':'MODEL_PREDICTED_ACTION_OBJECT_CAPTIONS_NOT_BOUNDING_BOXES',
            'selected_seconds':round(offset,4),'caption_count':len(captions),
            'caption_minimum_model_score':min_model_score,
            'captions':captions,'uses_ground_truth':False,
            'timing_note':'Concatenated source-time mapping. FFmpeg frame rounding may shift rendered timings slightly.'}


def captions_srt(captions: dict) -> str:
    text=[]
    for idx,row in enumerate(captions['captions'],1):
        if row['end']<=row['start'] or '\n' in row['text']:
            raise ObjectLabelError('Invalid caption for SRT')
        text.append(f"{idx}\n{_time_srt(row['start'])} --> {_time_srt(row['end'])}\n{row['text']}\n")
    return '\n'.join(text)+'\n' if text else ''


def objects_html_section(index: dict) -> str:
    from html import escape
    rows=[]
    for r in index['all_predicted_nouns']:
        name=escape(r['object_label'],quote=True)
        rows.append('<tr><td>'+name+'</td><td>'+str(r['top1_windows'])+'</td><td>'+
                    str(r['approximate_top1_seconds'])+'s</td><td>'+
                    ('Yes' if r['seen_in_highlights'] else 'No')+'</td><td>'+
                    f"{r['mean_top1_score']:.3f}"+'</td></tr>')
    return ('<section><h2>Object / noun labels predicted by the action model</h2>'
            '<p><strong>'+str(index['distinct_top1_nouns'])+'</strong> distinct noun classes over the full video; '
            '<strong>'+str(index['distinct_nouns_in_selected_highlights'])+
            '</strong> have top-1 evidence inside the selected highlights.</p>'
            '<p><small>These are <b>EPIC noun class predictions</b>, not independently detected or localized '
            'objects. The model supplies no bounding boxes. Lower scores may be incorrect.</small></p>'
            '<table><thead><tr><th>Predicted noun/object</th><th>Top-1 windows</th>'
            '<th>Approx. time</th><th>Selected</th><th>Mean score</th></tr></thead><tbody>'+
            ''.join(rows)+'</tbody></table></section>')
