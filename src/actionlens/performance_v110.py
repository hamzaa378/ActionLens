"""ActionLens v0.11.0: model-performance statistics, with explicit evidence boundaries.

Model-only profiling is annotation-free. Supervised evaluation is post-hoc and
MUST NOT feed back to video selection or choose thresholds on inspected videos.
This is not the official EPIC-KITCHENS evaluator.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import html
import io
import math
import statistics
from typing import Any

from .action_eval import detection_metrics, temporal_iou
from .epic_actions import Action, annotation_coverage
from .epic_selection_v090 import validate_full_windows


class PerformanceEvidenceError(ValueError):
    pass


def _finite_score(x:Any)->float:
    if isinstance(x,bool) or not isinstance(x,(int,float)):
        raise PerformanceEvidenceError('Invalid confidence data type')
    x=float(x)
    if not math.isfinite(x) or x<0 or x>1:
        raise PerformanceEvidenceError('Invalid confidence value')
    return x


def _validated_topk(raw:list[dict])->None:
    for i,r in enumerate(raw):
        top=r.get('top5')
        if not isinstance(top,list) or len(top)!=5:
            raise PerformanceEvidenceError(f'Expected five action pairs for window {i}')
        previous=math.inf; seen=set(); mass=0.0
        for rec in top:
            if not isinstance(rec,dict):
                raise PerformanceEvidenceError('Malformed top-5 item')
            v,n=rec.get('verb_class'),rec.get('noun_class')
            if not isinstance(v,int) or isinstance(v,bool) or not 0<=v<97 or not isinstance(n,int) or isinstance(n,bool) or not 0<=n<300:
                raise PerformanceEvidenceError('Invalid top-5 class ID')
            score=_finite_score(rec.get('confidence'))
            if score>previous+1e-7 or (v,n) in seen:
                raise PerformanceEvidenceError('Top-5 entries are unordered or duplicate')
            seen.add((v,n));previous=score;mass+=score
        if mass>1.00002:
            raise PerformanceEvidenceError('Top-5 joint probability mass exceeds one')
        if r['verb_class']!=top[0]['verb_class'] or r['noun_class']!=top[0]['noun_class'] or abs(_finite_score(r['confidence'])-top[0]['confidence'])>1e-6:
            raise PerformanceEvidenceError('Top-1 prediction inconsistent with top-5 evidence')


def _quantile(data:list[float],fraction:float)->float:
    xs=sorted(data);z=(len(xs)-1)*fraction;lo=int(z);hi=min(len(xs)-1,lo+1)
    return xs[lo]+(xs[hi]-xs[lo])*(z-lo)


def _round(x:float|None)->float|None:
    return round(float(x),6) if x is not None else None


def profile(report:dict)->dict[str,Any]:
    """Calculate reproducible model-only statistics; never read annotation files."""
    windows,duration,full=validate_full_windows(report)
    if not full:raise PerformanceEvidenceError('Full-video inference required')
    raw=report['raw_windows'];_validated_topk(raw)
    values=[_finite_score(r['confidence']) for r in raw]
    margins=[_finite_score(r['confidence'])-_finite_score(r['top5'][1]['confidence']) for r in raw]
    if any(m<0 for m in margins):raise PerformanceEvidenceError('Invalid ranked probabilities')
    bins=[0]*10
    for s in values:bins[min(9,int(s*10))]+=1
    pairs=Counter((r['verb_class'],r['noun_class']) for r in raw)
    verbs=Counter(r['verb_class'] for r in raw)
    nouns=Counter(r['noun_class'] for r in raw)
    quarters=[{'windows':0,'mean_top1_score':None,'distinct_pairs':0} for _ in range(4)]
    for q in range(4):
        group=[r for r in raw if min(3,int(4*r['window_start']/duration))==q]
        quarters[q]={'windows':len(group),
                     'mean_top1_score':_round(statistics.mean(r['confidence'] for r in group)) if group else None,
                     'distinct_pairs':len({(r['verb_class'],r['noun_class']) for r in group})}
    changes=sum(a['verb_class']!=b['verb_class'] or a['noun_class']!=b['noun_class'] for a,b in zip(raw,raw[1:]))
    runtime=report['model'].get('runtime_seconds')
    runtime=float(runtime) if isinstance(runtime,(float,int)) and not isinstance(runtime,bool) else float('nan')
    runtime_ok=math.isfinite(runtime) and runtime>0
    return {
      'release':'0.11.0', 'status':'MODEL_ONLY_DESCRIPTIVE_STATISTICS_NO_ACCURACY',
      'video_id':raw[0]['video_id'], 'model_name':report['model']['model_name'],
      'checkpoint_sha256':report['model']['checkpoint_sha256'],
      'video_duration_seconds':duration, 'source_windows':len(raw),
      'predicted_event_intervals':len(report.get('event_predictions',[])),
      'distinct_verbs':len(verbs),'distinct_nouns':len(nouns),'distinct_action_pairs':len(pairs),
      'score_statistics':{
        'mean_top1_score':_round(statistics.mean(values)),
        'median_top1_score':_round(statistics.median(values)),
        'p10_top1_score':_round(_quantile(values,.1)),
        'p90_top1_score':_round(_quantile(values,.9)),
        'mean_top1_top2_margin':_round(statistics.mean(margins)),
        'low_score_below_030':sum(v<.30 for v in values),
        'high_score_at_least_070':sum(v>=.70 for v in values),
        'low_margin_below_008':sum(v<.08 for v in margins),
        'score_histogram':[{'lower':i/10,'upper':(i+1)/10,'count':bins[i]} for i in range(10)],
      },
      'time_statistics':{
        'model_wall_seconds':_round(runtime) if runtime_ok else None,
        'video_seconds_per_wall_second':_round(duration/runtime) if runtime_ok else None,
        'model_windows_per_wall_second':_round(len(raw)/runtime) if runtime_ok else None,
        'wall_milliseconds_per_window':_round(runtime*1000/len(raw)) if runtime_ok else None,
        'source_duration_seconds':duration,
        'timing_note':'End-to-end measured inference elapsed time includes decoding and overhead; not pure neural-network latency.'
      },
      'top_pairs':[{'verb_class':v,'noun_class':n,'windows':count} for (v,n),count in sorted(pairs.items(),key=lambda q:(-q[1],q[0]))[:20]],
      'temporal_quarters':quarters,'adjacent_pair_changes':changes,
      'adjacent_pair_change_fraction':_round(changes/max(1,len(raw)-1)),
      'annotations_loaded':False,
      'limitations':['Top-1 joint scores are not calibrated action correctness probabilities.',
                     'Score distribution is NOT model accuracy, F1, mAP, or a benchmark score.',
                     'One repeatedly inspected validation video cannot establish generalization.',
                     'No independent object bounding-box detector has been evaluated.']
    }


def _gt_alignment(w:dict,gt:list[Action])->tuple[Action|None,str]:
    """Only score clips whose midpoint lies in a single distinct annotated pair.

    Multiple GT instances of the *same* pair are not label-ambiguous. Annotation
    gaps are skipped and never silently counted as negative examples.
    """
    middle=(float(w['window_start'])+float(w['window_end']))/2
    matched=[a for a in gt if a.start<=middle<a.end]
    if not matched:return None,'unannotated'
    if len({(a.verb_class,a.noun_class) for a in matched})!=1:return None,'ambiguous_gt'
    return matched[0],'matched'


def _class_recall(rows:list[tuple[int,int]])->dict[str,Any]:
    """Each tuple is (true class, predicted class), classes with GT support only."""
    support=Counter(a for a,b in rows)
    correct=Counter(a for a,b in rows if a==b)
    out=[{'class_id':k,'gt_support':support[k], 'correct':correct[k],
          'recall':_round(correct[k]/support[k])} for k in sorted(support)]
    return {'macro_recall':_round(sum(item['recall'] for item in out)/len(out)) if out else None,
            'per_class':out}


def _correctness_by_bin(pairs:list[tuple[float,bool]])->dict[str,Any]:
    bins=[];num=0.;n=0
    for i in range(10):
        records=[(s,y) for s,y in pairs if min(9,int(s*10))==i]
        if not records:
            bins.append({'lower':i/10,'upper':(i+1)/10,'n':0,'mean_score':None,'empirical_pair_correctness':None})
            continue
        score=statistics.mean(x for x,y in records);acc=sum(y for x,y in records)/len(records)
        bins.append({'lower':i/10,'upper':(i+1)/10,'n':len(records),
                     'mean_score':_round(score),'empirical_pair_correctness':_round(acc)})
        num+=len(records)*abs(score-acc);n+=len(records)
    return {'bins':bins,'uncalibrated_score_gap':_round(num/n) if n else None,
            'note':'Heuristic window-level confidence gap for midpoint-aligned annotated clips, NOT validated probability calibration or official ECE.'}


def _event_correctness(gt:list[Action],predictions:list[dict],iou:float)->list[dict]:
    """One-to-one greedy matching per GT class; preserve false-positive classes."""
    if not 0<iou<=1:raise PerformanceEvidenceError('Invalid temporal IoU')
    groups=defaultdict(list)
    for i,g in enumerate(gt):groups[(g.verb_class,g.noun_class)].append((i,g))
    checked=[];used=set()
    for p in sorted(predictions,key=lambda p:(-_finite_score(p['confidence']),p['start'],p['end'],p['verb_class'],p['noun_class'])):
        pair=(p['verb_class'],p['noun_class']);best=None
        for index,a in groups.get(pair,[]):
            if index in used:continue
            tiou=temporal_iou((p['start'],p['end']),(a.start,a.end))
            if best is None or tiou>best[0]:best=(tiou,index)
        match=best is not None and best[0]+1e-9>=iou
        if match:used.add(best[1])
        checked.append({'confidence':_finite_score(p['confidence']), 'correct':bool(match)})
    return checked


def evaluate(report:dict,gt:list[Action],*,comparators:dict[str,list[dict]]|None=None,
             smoothed_events:list[dict]|None=None)->dict[str,Any]:
    """Exploratory post-hoc metrics, with no annotation access in selection.

    Clip agreement is measured against the unique EPIC annotation at clip
    midpoint, NOT the official trimmed-video action-recognition protocol.
    """
    base=profile(report);raw=report['raw_windows'];duration=base['video_duration_seconds']
    if not gt or any(g.video_id!=base['video_id'] for g in gt):
        raise PerformanceEvidenceError('Missing GT or annotation video ID mismatch')
    if any(g.end>duration+0.25 or g.start<0 for g in gt):
        raise PerformanceEvidenceError('GT timestamp exceeds source video duration')
    matched=[];skips=Counter()
    for w in raw:
        a,reason=_gt_alignment(w,gt)
        if a is None:
            skips[reason]+=1;continue
        top=w['top5'];v=w['verb_class'];n=w['noun_class']
        matched.append({'gt_verb':a.verb_class,'gt_noun':a.noun_class,
          'pred_verb':v,'pred_noun':n, 'score':_finite_score(w['confidence']),
          'verb_correct':v==a.verb_class,'noun_correct':n==a.noun_class,
          'pair_correct':(v,n)==(a.verb_class,a.noun_class),
          'top5_pair_hit':any((r['verb_class'],r['noun_class'])==(a.verb_class,a.noun_class) for r in top),
          'top5_verb_hit':any(r['verb_class']==a.verb_class for r in top),
          'top5_noun_hit':any(r['noun_class']==a.noun_class for r in top),
          'window_start':w['window_start']})
    counts=len(matched)
    rates={key:_round(sum(r[key] for r in matched)/counts) if counts else None
           for key in ('verb_correct','noun_correct','pair_correct','top5_verb_hit','top5_noun_hit','top5_pair_hit')}
    selective=[]
    for threshold in (0.0,0.3,0.5,0.7,0.9):
        kept=[r for r in matched if r['score']>=threshold]
        selective.append({'score_threshold':threshold,'retained_clips':len(kept),
          'retention_fraction':_round(len(kept)/counts) if counts else None,
          'pair_agreement_retained':_round(sum(r['pair_correct'] for r in kept)/len(kept)) if kept else None,
          'abstained_clips':counts-len(kept)})
    pair_errors=Counter((r['gt_verb'],r['gt_noun'],r['pred_verb'],r['pred_noun']) for r in matched if not r['pair_correct'])
    gt_times={(g.verb_class,g.noun_class) for g in gt}
    events=report.get('event_predictions')
    if not isinstance(events,list):raise PerformanceEvidenceError('Missing temporal action detections')
    from .action_eval import validate_predictions
    events=validate_predictions(events,video_id=base['video_id'],duration=duration)
    reference=detection_metrics(gt,events)
    events_by_iou={}
    for tiou in (.1,.3,.5):
        records=_event_correctness(gt,events,tiou)
        tp=sum(x['correct'] for x in records);fp=len(records)-tp;fn=len(gt)-tp
        events_by_iou[str(tiou)]={'tp':tp,'fp':fp,'fn':fn,
          'precision':_round(tp/(tp+fp)) if tp+fp else 0.,
          'recall':_round(tp/(tp+fn)) if tp+fn else 0.,
          'f1':_round(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.,
          'confidence_reliability':_correctness_by_bin([(x['confidence'],x['correct']) for x in records])}
    comparisons={}
    if comparators:
        for name,spans in sorted(comparators.items()):
            comparisons[name]={k:v for k,v in annotation_coverage(gt,spans,duration).items() if k!='action_details'}
    temporal_alternative=None
    if smoothed_events is not None:
        smoothed=validate_predictions(smoothed_events,video_id=base['video_id'],duration=duration)
        temporal_alternative={'method':'FIXED_V100_TOP5_TEMPORAL_GRID_UNTUNED',
           'event_count':len(smoothed),'internal_detection':detection_metrics(gt,smoothed),
           'not_deployed':True,
           'warning':'Exploratory side-by-side comparison on inspected P01_11; never auto-select better variant using validation ground truth.'}
    return {
      'release':'0.11.0','status':'EXPLORATORY_ONE_VIDEO_ANNOTATED_EVALUATION_NOT_OFFICIAL',
      'video_id':base['video_id'],'checkpoint_sha256':base['checkpoint_sha256'],
      'gt_event_count':len(gt),'distinct_gt_pairs':len(gt_times),
      'clip_midpoint_agreement':{
        'protocol':'GT action at 4-second clip midpoint; skip gaps or conflicting simultaneous labels',
        'eligible_windows':counts,'unannotated_windows':skips['unannotated'],
        'ambiguous_windows':skips['ambiguous_gt'],
        'rates':rates,
        'verb_macro':_class_recall([(r['gt_verb'],r['pred_verb']) for r in matched]),
        'noun_macro':_class_recall([(r['gt_noun'],r['pred_noun']) for r in matched]),
        'error_pairs_top20':[{'gt_verb':gv,'gt_noun':gn,'pred_verb':pv,'pred_noun':pn,'windows':c}
                              for (gv,gn,pv,pn),c in sorted(pair_errors.items(),key=lambda q:(-q[1],q[0]))[:20]],
        'confidence_reliability':_correctness_by_bin([(r['score'],r['pair_correct']) for r in matched]),
        'selective_prediction_coverage_tradeoff':selective
      },
      'temporal_detection':{'status':'INTERNAL_NONORGANIZER_METRICS',
         'mean_map':reference['mean_map'], 'per_iou':events_by_iou,
         'underlying_map':reference},
      'optional_fixed_temporal_consensus_comparison':temporal_alternative,
      'highlight_coverage':comparisons,
      'data_usage':{'ground_truth_used_in_inference':False,'ground_truth_used_in_selection':False,
                    'ground_truth_used_for_reporting_only':True,
                    'independent_test_videos':0,
                    'confidence_intervals':None,
                    'reason_no_confidence_interval':'Single inspected video; windows are correlated and cannot be bootstrapped as independent samples.'},
      'limitations':['Clip midpoint agreement is not the official EPIC trimmed-clip action accuracy.',
                     'Internal temporal AP is single-video macro AP over observed GT action pairs.',
                     'Top-5 verb/noun checks are induced by joint top-5 pairs, not full marginal top-5.',
                     'This video was used repeatedly for development; use new participant-disjoint videos for unbiased evaluation.']
    }


def stats_csv(profile_data:dict)->str:
    s=profile_data['score_statistics'];p=profile_data['time_statistics']
    rows=[('window_count',profile_data['source_windows']),
          ('mean_top1_score',s['mean_top1_score']),('median_top1_score',s['median_top1_score']),
          ('high_score_at_least_070',s['high_score_at_least_070']),
          ('low_score_below_030',s['low_score_below_030']),
          ('distinct_action_pairs',profile_data['distinct_action_pairs']),
          ('inference_wall_seconds',p['model_wall_seconds']),
          ('video_seconds_per_wall_second',p['video_seconds_per_wall_second'])]
    buf=io.StringIO();w=csv.writer(buf,lineterminator='\n');w.writerow(['metric','value']);w.writerows(rows)
    return buf.getvalue()


def _svg_bars(rows:list[tuple[str,float]],max_val:float|None=None)->str:
    if not rows:return ''
    max_val=max_val or max(float(val) for name,val in rows) or 1
    chunks=[]
    for i,(name,val) in enumerate(rows):
        width=max(0,min(620,620*val/max_val))
        chunks.append(f'<text x="1" y="{i*34+18}" font-size="12">{html.escape(name)}</text>'
                      f'<rect x="120" y="{i*34+6}" width="{width:.1f}" height="20" rx="3" fill="#2563eb"/>'
                      f'<text x="{min(745,125+width):.1f}" y="{i*34+21}" font-size="12">{val:.3f}</text>')
    return '<svg viewBox="0 0 800 '+str(34*len(rows)+10)+'" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Performance comparison bar chart">'+''.join(chunks)+'</svg>'


def dashboard(model_only:dict,gt_metrics:dict|None=None)->str:
    """Portable offline performance dashboard. Inline SVG, no remote assets."""
    s=model_only['score_statistics'];p=model_only['time_statistics']
    hist=[(f"{r['lower']:.1f}–{r['upper']:.1f}",r['count']) for r in s['score_histogram']]
    e=('<h2>Model outputs — descriptive only</h2><p>Average top-1 score: '+str(s['mean_top1_score'])+
       '; median: '+str(s['median_top1_score'])+'; distinct action pairs: '+str(model_only['distinct_action_pairs'])+'.</p>')
    e+='<p>Model processing wall time: '+str(p['model_wall_seconds'])+' seconds. These confidence scores are not accuracy.</p>'
    e+='<h3>Top-1 score distribution (window counts)</h3>'+_svg_bars(hist)
    e+='<h3>Frequent predicted verb–object pairs</h3><table><tr><th>Action</th><th>Top-1 windows</th></tr>'
    e+=''.join('<tr><td>'+html.escape(str(t.get('verb','verb '+str(t['verb_class']))))+' / '+
               html.escape(str(t.get('noun','noun '+str(t['noun_class']))))+'</td><td>'+str(t['windows'])+'</td></tr>'
               for t in model_only['top_pairs'][:12])+'</table>'
    if gt_metrics is not None:
        z=gt_metrics['clip_midpoint_agreement'];rates=z['rates']
        e+=('<h2>Exploratory annotated agreement</h2><p>Eligible windows: '+str(z['eligible_windows'])+
            '; skipped unannotated: '+str(z['unannotated_windows'])+'; conflicting labels: '+str(z['ambiguous_windows'])+'.</p>')
        e+='<p>Only midpoint-aligned clips are measured. Not official trimmed-clip accuracy.</p>'
        metric_bars=[(k.replace('_',' '),float(v)) for k,v in rates.items() if v is not None]
        e+=_svg_bars(metric_bars,1)
        temporal=gt_metrics['temporal_detection']['per_iou']
        e+='<h3>Internal temporal precision / recall / F1 by IoU</h3>'
        e+='<table><tr><th>IoU</th><th>Precision</th><th>Recall</th><th>F1</th></tr>'
        e+=''.join(f'<tr><td>{html.escape(t)}</td><td>{d["precision"]:.4f}</td><td>{d["recall"]:.4f}</td><td>{d["f1"]:.4f}</td></tr>' for t,d in temporal.items())+'</table>'
        e+='<p>Internal single-video temporal mAP: '+str(gt_metrics['temporal_detection']['mean_map'])+'. Not organizer mAP.</p>'
        if gt_metrics['highlight_coverage']:
            e+='<h3>Post-hoc highlight coverage</h3>'+_svg_bars([(name,metric['distinct_pair_coverage']) for name,metric in gt_metrics['highlight_coverage'].items()],1)
        e+='<p>No independent held-out model evaluation or valid confidence interval is available from this one video.</p>'
    else:e+='<p>No ground-truth annotation was loaded. Accuracy, precision, recall, F1 and temporal mAP are intentionally absent.</p>'
    safe=html.escape(model_only['video_id'])
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>ActionLens v0.11.0 performance · '+safe+'</title><style>body{font:15px/1.6 system-ui;max-width:970px;margin:auto;padding:24px;color:#172536;background:#f7f8fb}section{background:#fff;padding:25px;border-radius:12px;border:1px solid #d9e0e8;margin:12px 0}h1{margin-bottom:0}svg{width:100%;height:auto}table{border-collapse:collapse;width:100%}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left}.note{color:#555}</style></head><body>'
            '<h1>ActionLens · Model performance statistics</h1><p class="note">Video '+safe+' · research diagnostic, not an official EPIC or XR challenge score</p><section>'+e+'</section></body></html>')
