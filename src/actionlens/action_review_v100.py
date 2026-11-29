"""v0.10: independent EPIC-model evidence review, NOT a challenge prediction.

No EPIC ground-truth action or validation annotation files are imported here.
Approximate 1-second model-evidence bins must not be described as calibrated
boundaries or a trained temporal-localization system.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import csv
import hashlib
import html
import io
import json
import math
from typing import Any

from .epic_selection_v090 import validate_full_windows, EPICSelectionError

# Explicit, static, *non-official* action-family rules. Never pass this as the
# organizer's required label unless an official taxonomy is supplied/mapped.
FAMILY_VERBS = {
    'cleaning_and_washing': {'wash','clean','wipe','scrub','rinse','dry','squeeze','brush','sweep','mop'},
    'food_preparation': {'cut','chop','slice','peel','cook','bake','fry','boil','stir','mix','pour','spread','knead','prepare','season'},
    'object_handling': {'put','take','pick','place','move','open','close','carry','insert','remove','throw','fold','sort','arrange','pull','push','lift'},
}

class ActionReviewError(ValueError):
    pass


def _check_top5(raw_windows: list[dict]) -> None:
    for i, window in enumerate(raw_windows):
        seen=set()
        top5=window.get('top5')
        if not isinstance(top5,list) or not 1<=len(top5)<=5:
            raise ActionReviewError(f'Window {i}: invalid top5')
        prior=1.000001
        for entry in top5:
            if not isinstance(entry,dict):
                raise ActionReviewError(f'Window {i}: non-object class evidence')
            verb,noun=entry.get('verb_class'),entry.get('noun_class')
            val=entry.get('confidence')
            if (type(verb) is not int or not 0<=verb<97 or type(noun) is not int or not 0<=noun<300
                    or not isinstance(val,(int,float)) or isinstance(val,bool)
                    or not math.isfinite(float(val)) or not 0<=float(val)<=prior):
                raise ActionReviewError(f'Window {i}: malformed or unordered model evidence')
            pair=(verb,noun)
            if pair in seen:
                raise ActionReviewError(f'Window {i}: repeated top5 class')
            seen.add(pair); prior=float(val)+1e-7


def _map_id(mapping:dict, class_id:int)->str:
    value=mapping.get(class_id)
    if isinstance(value,dict):value=value.get('key')
    if not isinstance(value,str) or not value.strip():
        raise ActionReviewError(f'Official class name missing for id {class_id}')
    return value.strip()


def candidate_video_family(windows:list[dict], verb_classes:dict) -> dict:
    """Untrained heuristic; confidence means share of weighted top-1 votes."""
    votes=Counter()
    counts=Counter()
    for r in windows:
        verb=_map_id(verb_classes,r['verb_class']).lower()
        family=next((name for name, values in FAMILY_VERBS.items() if verb in values),'other_activity')
        # Use top-1 only; probability scores are not calibrated across clips.
        votes[family]+=max(.01,float(r['confidence']))
        counts[family]+=1
    total=sum(votes.values())
    if total<=0:raise ActionReviewError('Empty video-classification evidence')
    ranked=sorted(votes,key=lambda k:(-votes[k],k))
    return {'status':'UNOFFICIAL_HEURISTIC_VIDEO_FAMILY_NOT_ORGANIZER_LABEL',
            'candidate':ranked[0],
            'candidate_vote_share':round(votes[ranked[0]]/total,6),
            'all_family_vote_shares':{x:round(votes[x]/total,6) for x in sorted(votes)},
            'top1_window_counts':{x:counts[x] for x in sorted(counts)},
            'unknown_official_class_vocabulary':True,
            'note':'Non-trained, non-official family of the model-predicted verbs; do not overwrite v0.9 label.'}


def build_review(report:dict, verb_classes:dict, noun_classes:dict,
                 *, bin_seconds:float=1.0,min_score:float=.20,min_margin:float=.08,
                 min_event_seconds:float=2.0) ->dict[str,Any]:
    """Project top-5 clip probabilities onto a time grid, then mark ambiguity.

    Does not use validation annotations, does not learn action boundaries,
    and does not replace the original v0.9 selected highlight output.
    """
    windows,duration,complete=validate_full_windows(report)
    if not complete:raise ActionReviewError('Complete video required')
    raw=report['raw_windows']
    _check_top5(raw)
    if not (math.isfinite(bin_seconds) and .25<=bin_seconds<=2):
        raise ActionReviewError('Invalid diagnostic grid resolution')
    if not (math.isfinite(min_score) and 0<=min_score<1 and
            math.isfinite(min_margin) and 0<=min_margin<1 and
            math.isfinite(min_event_seconds) and min_event_seconds>=bin_seconds):
        raise ActionReviewError('Invalid evidence thresholds')
    if set(verb_classes)!=set(range(97)) or set(noun_classes)!=set(range(300)):
        raise ActionReviewError('Official 97-verb and 300-noun vocabularies required')
    bins=[]; total_bins=math.ceil(duration/bin_seconds)
    for i in range(total_bins):
        begin=round(i*bin_seconds,8);end=min(duration,round((i+1)*bin_seconds,8))
        middle=(begin+end)/2
        evidence=defaultdict(float)
        weight_sum=0.; supporting=0
        for w in raw:
            a=float(w['window_start']);b=float(w['window_end'])
            if a<=middle<b or (i==total_bins-1 and abs(middle-b)<1e-8):
                middle_clip=(a+b)/2
                scale=.35+.65*max(0,1-abs(middle-middle_clip)/max((b-a)/2,1e-6))
                weight_sum+=scale;supporting+=1
                for item in w['top5']:
                    evidence[(item['verb_class'],item['noun_class'])]+=scale*float(item['confidence'])
        if not supporting or weight_sum<=0:
            raise ActionReviewError(f'Model prediction coverage gap at {begin}s')
        ranking=sorted(((pair,score/weight_sum) for pair,score in evidence.items()),
                       key=lambda item:(-item[1],item[0]))
        winner,score=ranking[0]
        second=ranking[1][1] if len(ranking)>1 else 0.
        margin=score-second
        confident=(score>=min_score and margin>=min_margin)
        bins.append({'start':round(begin,4),'end':round(end,4),
                     'verb_class':winner[0] if confident else None,
                     'noun_class':winner[1] if confident else None,
                     'best_pair':list(winner),
                     'best_score':round(score,6),'margin':round(margin,6),
                     'supporting_clips':supporting,'ambiguous':not confident})
    # Mark one-bin transitions as ambiguous by default, rather than forcing
    # an adjacent class when the model evidence is unstable.
    events=[];idx=0
    while idx<len(bins):
        one=bins[idx]; pair=(one['verb_class'],one['noun_class'])
        if pair[0] is None:idx+=1;continue
        j=idx+1
        while j<len(bins) and (bins[j]['verb_class'],bins[j]['noun_class'])==pair:j+=1
        start,end=bins[idx]['start'],bins[j-1]['end']
        if end-start>=min_event_seconds-1e-6:
            events.append({'start':round(start,4),'end':round(end,4),
                           'verb_class':pair[0],'noun_class':pair[1],
                           'verb':_map_id(verb_classes,pair[0]),
                           'noun':_map_id(noun_classes,pair[1]),
                           'mean_evidence':round(sum(x['best_score'] for x in bins[idx:j])/(j-idx),6),
                           'minimum_supporting_clips':min(x['supporting_clips'] for x in bins[idx:j]),
                           'boundary_method':'TOP5_OVERLAP_VOTING_GRID_NOT_GROUND_TRUTH'})
        idx=j
    raw_pairs=Counter((r['verb_class'],r['noun_class']) for r in raw)
    duration_uncertain=sum(x['end']-x['start'] for x in bins if x['ambiguous'])
    label=candidate_video_family(windows,verb_classes)
    return {'release':'0.10.0','status':'MODEL_ONLY_TEMPORAL_DIAGNOSTIC_NOT_CHALLENGE_READY',
            'video_id':windows[0]['video_id'],'duration_seconds':duration,
            'model_name':report['model']['model_name'],
            'checkpoint_sha256':report['model']['checkpoint_sha256'],
            'source_window_count':len(windows),'grid_seconds':bin_seconds,
            'thresholds':{'minimum_top5_score':min_score,'minimum_margin':min_margin,
                          'minimum_event_seconds':min_event_seconds},
            'video_family_hypothesis':label,
            'metrics':{'grid_bins':len(bins),'uncertain_seconds':round(duration_uncertain,4),
                       'uncertain_fraction':round(duration_uncertain/duration,6),
                       'proposed_intervals':len(events),'top1_distinct_pairs':len(raw_pairs),
                       'grid_distinct_pairs':len({(b['verb_class'],b['noun_class']) for b in bins if not b['ambiguous']})},
            'proposed_events':events,'bins':bins,
            'limitations':['Only top-5 clip probabilities available; absent classes have unknown probability mass.',
                           'Scores are not calibrated event probabilities.',
                           'One-second grid boundaries are approximations, not validated temporal localization.',
                           'Video-family hypothesis is not the official video label.',
                           'P01_11 validation data has been examined; this is a development diagnostic.'],
            'ground_truth_used':False,'modifies_v090_outputs':False}


def bins_csv(review:dict)->str:
    buf=io.StringIO(newline='')
    writer=csv.writer(buf,lineterminator='\n')
    writer.writerow(['start_seconds','end_seconds','best_verb_id','best_noun_id','model_evidence_score',
                     'top1_margin','supporting_clips','ambiguous'])
    for b in review['bins']:
        writer.writerow([b['start'],b['end'],b['best_pair'][0],b['best_pair'][1],
                         b['best_score'],b['margin'],b['supporting_clips'],int(b['ambiguous'])])
    return buf.getvalue()


def review_html(review:dict)->str:
    """Offline HTML summary: no CDN, scripts, or remote requests."""
    escape=lambda x:html.escape(str(x),quote=True)
    duration=review['duration_seconds']
    spans=[]
    for e in review['proposed_events']:
        left=100*e['start']/duration;width=100*(e['end']-e['start'])/duration
        title=escape(f"{e['verb']} / {e['noun']}, {e['start']} to {e['end']}s")
        spans.append(f'<span class="segment" style="left:{left:.5f}%;width:{width:.5f}%" title="{title}"></span>')
    events=''.join('<tr><td>'+escape(f"{e['start']:.1f}–{e['end']:.1f}")+'</td><td>'+
                   escape(e['verb'])+' / '+escape(e['noun'])+'</td><td>'+escape(e['mean_evidence'])+'</td></tr>'
                   for e in review['proposed_events'][:150])
    family=review['video_family_hypothesis']
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ActionLens v0.10 · {escape(review['video_id'])}</title>
<style>body{{background:#f7f8fa;color:#1f2937;font:15px/1.6 system-ui;margin:auto;padding:32px;max-width:1050px}}
section{{background:white;border:1px solid #e5e7eb;border-radius:12px;padding:24px;margin:20px 0}}
h1{{margin:0}}.meta{{color:#555}}.track{{background:#ebedf0;height:38px;position:relative;border-radius:5px;overflow:hidden}}
.segment{{position:absolute;top:0;bottom:0;background:#2563eb;border-right:1px solid white}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:8px;border-bottom:1px solid #eee}}
small{{color:#555}}</style></head><body><h1>ActionLens · Model Evidence Review</h1>
<p class="meta">Video {escape(review['video_id'])} · {duration:.3f}s · EPIC TSM · Unofficial research diagnostic</p>
<section><h2>Video activity hypothesis</h2><p><strong>{escape(family['candidate'])}</strong>
({100*family['candidate_vote_share']:.1f}% of confidence-weighted top-1 votes)</p>
<small>NOT an organizer category, calibrated confidence, or final challenge video label.</small></section>
<section><h2>Approximate temporal evidence</h2><div class="track">{''.join(spans)}</div>
<p>{review['metrics']['proposed_intervals']} candidate intervals · {review['metrics']['uncertain_fraction']*100:.1f}% ambiguous grid time</p>
<small>Model-only top-5 overlap voting at {review['grid_seconds']}s resolution. Not validated boundaries.</small></section>
<section><h2>Candidate actions</h2><table><thead><tr><th>Seconds</th><th>Verb / noun</th><th>Mean evidence</th></tr></thead><tbody>{events}</tbody></table></section>
<p class="meta">Original v0.9 highlights and annotated ground truth are not modified or embedded in this page.</p></body></html>'''
