"""ActionLens v0.14: rigorous model statistics and one fixed TOP-5 sequence candidate.

Construction of candidate predictions and model-only diagnostics NEVER uses annotations.
Supervised diagnostics are post-hoc, exploratory, and never select a winner.
This is NOT model retraining, calibrated probabilities or official EPIC evaluation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import html
import math
from statistics import mean, median
from typing import Any

from .action_eval import detection_metrics, validate_predictions, temporal_iou
from .epic_selection_v090 import validate_full_windows
from .performance_v110 import _validated_topk, _gt_alignment

CANDIDATE_ID = 'V140_FROZEN_TOP5_SEQUENCE_DP'
# Fixed a priori transition penalty in natural-log score units. Do NOT fit to P01_11.
TRANSITION_PENALTY = 0.55

class AdvancedStatisticsError(ValueError):
    pass


def _rnd(x:float|None)->float|None:
    return None if x is None else round(float(x),6)


def _validate(report:dict)->tuple[list[dict],float,str]:
    windows,duration,full=validate_full_windows(report)
    if not full: raise AdvancedStatisticsError('Full-video EPIC model predictions required')
    _validated_topk(report['raw_windows'])
    return report['raw_windows'],duration,windows[0]['video_id']


def frozen_sequence_candidate(report:dict)->dict:
    """Fixed 5-best Viterbi sequence decoding. No labels, GT, training, or tuning.

    The same decoded pair must belong to the model's top five at that window;
    state change has fixed cost. Uses log probabilities, keeps original source.
    """
    rows,duration,video_id=_validate(report)
    frames=[]
    for row in rows:
        scores={(int(item['verb_class']),int(item['noun_class'])):float(item['confidence']) for item in row['top5']}
        frames.append(scores)
    path=[];dp={pair:math.log(max(v,1e-12)) for pair,v in frames[0].items()};back=[]
    for current in frames[1:]:
        next_dp={};parent={}
        for pair,s in current.items():
            predecessor=max(dp, key=lambda old:(dp[old]-(0 if old==pair else TRANSITION_PENALTY), -old[0],-old[1]))
            next_dp[pair]=dp[predecessor]-(0 if predecessor==pair else TRANSITION_PENALTY)+math.log(max(s,1e-12))
            parent[pair]=predecessor
        dp=next_dp;back.append(parent)
    state=max(dp, key=lambda p:(dp[p],-p[0],-p[1]))
    path=[state]
    for parents in reversed(back):
        state=parents[state];path.append(state)
    path.reverse()
    if len(path)!=len(rows):raise AdvancedStatisticsError('Dynamic-programming path length mismatch')
    sequences=[];changed=0
    for index,(row,pair) in enumerate(zip(rows,path)):
        rank=next(k for k,r in enumerate(row['top5'],1) if (r['verb_class'],r['noun_class'])==pair)
        if rank!=1:changed+=1
        center=(float(row['window_start'])+float(row['window_end']))/2
        start=max(0.,center-1.)
        next_center=((float(rows[index+1]['window_start'])+float(rows[index+1]['window_end']))/2) if index+1<len(rows) else None
        end=min(duration, max(start+1e-6, next_center-1.)) if next_center is not None else duration
        sequences.append({'window_index':index,'verb_class':pair[0],'noun_class':pair[1],
                          'rank_in_original_top5':rank,'chosen_score':float(row['top5'][rank-1]['confidence']),
                          'start':round(start,6),'end':round(end,6)})
    events=[]
    for record in sequences:
        if (events and (events[-1]['verb_class'],events[-1]['noun_class'])==(record['verb_class'],record['noun_class'])
                and abs(events[-1]['end']-record['start'])<.00001):
            prev=events[-1]
            span=prev['end']-prev['start'];new_span=record['end']-record['start']
            prev['confidence']=(prev['confidence']*span+record['chosen_score']*new_span)/(span+new_span)
            prev['end']=record['end']
        else:
            events.append({'video_id':video_id,'verb_class':record['verb_class'],'noun_class':record['noun_class'],
                           'start':record['start'],'end':record['end'],'confidence':record['chosen_score']})
    events=[{**r,'confidence':round(r['confidence'],8)} for r in events]
    events=validate_predictions(events,video_id=video_id,duration=duration)
    orig=[(x['verb_class'],x['noun_class']) for x in rows]
    return {
        'release':'0.14.0','id':CANDIDATE_ID,'status':'FROZEN_MODEL_ONLY_SEQUENTIAL_RERANK_NO_GROUND_TRUTH',
        'video_id':video_id,'checkpoint_sha256':report['model']['checkpoint_sha256'],
        'parameters':{'method':'viterbi_natural_log_top5','transition_penalty':TRANSITION_PENALTY,
                      'allowed_candidates_per_window':5,'window_decoding_seconds':2.0},
        'source_windows':len(rows), 'changed_top1_windows':changed,
        'original_top1_changes':sum(a!=b for a,b in zip(orig,orig[1:])),
        'candidate_pair_changes':sum(a!=b for a,b in zip(path,path[1:])),
        'candidate_events':events,'candidate_event_count':len(events),
        'decoded_windows':sequences,
        'original_predictions_unchanged':True,'weights_modified':False,'ground_truth_used':False,
        'winner_selected':False,
        'limitations':['Model scores are not calibrated probabilities',
                       'Top-5 constrained decoding cannot recover a true class absent from top five',
                       'Two-second temporal cells remain approximate',
                       'Frozen preset must be evaluated on unseen participants before promotion']}


def model_profile(report:dict, candidate:dict)->dict:
    rows,duration,video_id=_validate(report)
    if candidate['video_id']!=video_id or candidate['source_windows']!=len(rows):
        raise AdvancedStatisticsError('Candidate provenance inconsistent')
    top_scores=[float(r['confidence']) for r in rows]
    margins=[r['top5'][0]['confidence']-r['top5'][1]['confidence'] for r in rows]
    masses=[sum(t['confidence'] for t in r['top5']) for r in rows]
    other=[max(0,1-v) for v in masses]
    summary=[]
    for q in range(4):
        segment=[r for r in rows if min(3,int(4*float(r['window_start'])/duration))==q]
        summary.append({'quarter':q+1,'windows':len(segment),
                        'mean_top1_score':_rnd(mean(r['confidence'] for r in segment)) if segment else None,
                        'distinct_predicted_pairs':len({(r['verb_class'],r['noun_class']) for r in segment})})
    return {'release':'0.14.0','status':'ANNOTATION_FREE_MODEL_EVIDENCE_NOT_ACCURACY',
      'video_id':video_id,'source_windows':len(rows),'video_duration':duration,
      'checkpoint_sha256':report['model']['checkpoint_sha256'],
      'top1_score_mean':_rnd(mean(top_scores)),'top1_score_median':_rnd(median(top_scores)),
      'top1_margin_mean':_rnd(mean(margins)),'margin_below_005':sum(x<.05 for x in margins),
      'top5_mass_mean':_rnd(mean(masses)),'unobserved_tail_mass_mean':_rnd(mean(other)),
      'tail_mass_note':'Top-5 omits hundreds of classes. Do not derive full class NLL/Brier from truncated scores.',
      'score_quarters':summary,
      'candidate':{k:candidate[k] for k in ('id','original_top1_changes','candidate_pair_changes','changed_top1_windows','candidate_event_count')},
      'inference_runtime_seconds':report['model'].get('runtime_seconds'),
      'video_seconds_per_wall_second':_rnd(duration/report['model']['runtime_seconds']) if report['model'].get('runtime_seconds',0)>0 else None,
      'notes':['All diagnostics computed solely from pretrained model outputs','No GT loaded','No pretrained weights changed']}


def _rates(gt:int,pred:int,correct:int)->dict:
    p=correct/pred if pred else None
    r=correct/gt if gt else None
    return {'support':gt,'predicted':pred,'correct':correct,'precision':_rnd(p),
            'recall':_rnd(r),'f1':_rnd(2*p*r/(p+r)) if p is not None and r is not None and p+r else (0. if p is not None and r is not None else None)}


def _reliability(rows:list[dict])->dict:
    n=len(rows)
    if not n:raise AdvancedStatisticsError('No eligible labels for supervised evaluation')
    calibration=[]
    for i in range(10):
        selected=[r for r in rows if min(9,int(10*r['score']))==i]
        calibration.append({'bin':i,'count':len(selected),
                            'score_mean':_rnd(mean(r['score'] for r in selected)) if selected else None,
                            'pair_agreement':_rnd(mean(r['pair_ok'] for r in selected)) if selected else None})
    ece=sum(c['count']*abs(c['score_mean']-c['pair_agreement']) for c in calibration if c['count'])/n
    brier=sum((r['score']-r['pair_ok'])**2 for r in rows)/n
    risk=[]
    ranked=sorted(rows,key=lambda x:(-x['score'],x['window_index']))
    for coverage in (.1,.25,.5,.75,1.):
        count=max(1,math.ceil(n*coverage))
        selected=ranked[:count]
        risk.append({'nominal_fraction':coverage,'kept':count,'retention':_rnd(count/n),
                     'pair_agreement':_rnd(mean(r['pair_ok'] for r in selected)),
                     'error_rate':_rnd(1-mean(r['pair_ok'] for r in selected))})
    all_risk=[1-sum(r['pair_ok'] for r in ranked[:i])/i for i in range(1,n+1)]
    return {'sample_count':n,'top1_binary_correctness_brier':_rnd(brier),
            'ten_bin_empirical_score_gap_ece':_rnd(ece), 'ten_bin_reliability':calibration,
            'selective_risk_coverage':risk,'aurc_discrete':_rnd(mean(all_risk)),
            'warning':'Single inspected video, correlated windows, and uncalibrated joint top-1 scores. Not a valid calibration test or independent AURC estimate.'}


def _category(gt_pairs:list[tuple],pred_pairs:list[tuple])->dict:
    support=Counter(gt_pairs);predicted=Counter(pred_pairs);correct=Counter(g for g,p in zip(gt_pairs,pred_pairs) if g==p)
    ids=sorted(set(support)|set(predicted),key=str)
    classes=[{'class_id':list(i) if isinstance(i,tuple) else i,**_rates(support[i],predicted[i],correct[i])} for i in ids]
    eligible=[r for r in classes if r['support']>0]
    return {'supported_classes':len(eligible), 'macro_recall':_rnd(mean(r['recall'] for r in eligible)) if eligible else None,
            'macro_f1':_rnd(mean(r['f1'] or 0 for r in eligible)) if eligible else None,
            'weighted_f1':_rnd(sum(r['support']*(r['f1'] or 0) for r in eligible)/sum(r['support'] for r in eligible)) if eligible else None,
            'per_class':classes}


def supervised_profile(report:dict,candidate:dict,gt:list)->dict:
    rows,duration,video_id=_validate(report)
    if not gt or any(a.video_id!=video_id for a in gt):
        raise AdvancedStatisticsError('Incorrect or missing video ground truth')
    decoded=candidate['decoded_windows']
    if len(decoded)!=len(rows):raise AdvancedStatisticsError('Candidate must cover all source windows')
    aligned=[];skip=Counter()
    for i,w in enumerate(rows):
        g,status=_gt_alignment(w,gt)
        if g is None:skip[status]+=1;continue
        gt_pair=(g.verb_class,g.noun_class);top1=(w['verb_class'],w['noun_class'])
        cp=(decoded[i]['verb_class'],decoded[i]['noun_class'])
        allowed={(e['verb_class'],e['noun_class']) for e in w['top5']}
        if cp not in allowed:raise AdvancedStatisticsError('Candidate left model top five')
        aligned.append({'window_index':i,'start':w['window_start'],'gt_pair':gt_pair,'top1_pair':top1,
                        'candidate_pair':cp,'score':float(w['confidence']),
                        'verb_ok':int(g.verb_class==w['verb_class']),
                        'noun_ok':int(g.noun_class==w['noun_class']),
                        'pair_ok':int(gt_pair==top1),'candidate_ok':int(gt_pair==cp),
                        'gt_in_joint_top5':int(gt_pair in allowed)})
    if not aligned:raise AdvancedStatisticsError('No unambiguous annotated midpoint windows')
    n=len(aligned)
    cat=Counter(('both correct' if r['pair_ok'] else
                 'wrong noun only' if r['verb_ok'] else
                 'wrong verb only' if r['noun_ok'] else 'both verb and noun wrong') for r in aligned)
    possible=sum(r['gt_in_joint_top5'] for r in aligned)
    gt_v=[r['gt_pair'][0] for r in aligned];pd_v=[r['top1_pair'][0] for r in aligned]
    gt_n=[r['gt_pair'][1] for r in aligned];pd_n=[r['top1_pair'][1] for r in aligned]
    gt_p=[r['gt_pair'] for r in aligned];pd_p=[r['top1_pair'] for r in aligned]
    changes=sum(r['candidate_pair']!=r['top1_pair'] for r in aligned)
    orig=sum(r['pair_ok'] for r in aligned);cand=sum(r['candidate_ok'] for r in aligned)
    introduced=sum(r['pair_ok'] and not r['candidate_ok'] for r in aligned)
    corrected=sum((not r['pair_ok']) and r['candidate_ok'] for r in aligned)
    # Candidate generation must remain strictly annotation-free, evaluated ONLY now.
    base_events=validate_predictions(report['event_predictions'],video_id=video_id,duration=duration)
    cand_events=validate_predictions(candidate['candidate_events'],video_id=video_id,duration=duration)
    baseline_det=detection_metrics(gt,base_events)
    cand_det=detection_metrics(gt,cand_events)
    return {'release':'0.14.0','status':'EXPLORATORY_INSPECTED_VIDEO_NEVER_HELDOUT',
      'video_id':video_id,'source_windows':len(rows),'eligible_midpoint_windows':n,
      'excluded_unannotated':skip['unannotated'],'excluded_conflicting_annotations':skip['ambiguous_gt'],
      'gt_action_instances':len(gt),'recognition_error_attribution':dict(sorted(cat.items())),
      'original_top1_pair_agreement':_rnd(orig/n),
      'top5_pair_recoverable_fraction':_rnd(possible/n),
      'top5_pair_recoverable_wrong_top1':sum(r['gt_in_joint_top5'] and not r['pair_ok'] for r in aligned),
      'unrecoverable_outside_top5':n-possible,
      'clip_metrics':{'verb':_category(gt_v,pd_v),'noun':_category(gt_n,pd_n),'joint_pair':_category(gt_p,pd_p)},
      'reliability':_reliability(aligned),
      'frozen_candidate_recognition':{'id':CANDIDATE_ID,'eligible_changed_windows':changes,
          'original_correct':orig,'candidate_correct':cand,'corrected_original_errors':corrected,
          'introduced_new_errors':introduced,'original_agreement':_rnd(orig/n),
          'candidate_agreement':_rnd(cand/n),'delta_agreement':_rnd((cand-orig)/n)},
      'temporal_detection':{'baseline':{'event_count':len(base_events),'internal_map':baseline_det['mean_map'],
                            'per_iou':baseline_det['threshold_metrics']},
                            'frozen_candidate':{'event_count':len(cand_events),'internal_map':cand_det['mean_map'],
                            'per_iou':cand_det['threshold_metrics']},
                            'delta_internal_map':_rnd(cand_det['mean_map']-baseline_det['mean_map'])},
      'selected_winner':None,'used_annotations_during_candidate_generation':False,
      'uncertainty':{'valid_cross_video_confidence_interval':None,'independent_participant_groups':0},
      'limitations':['P01_11 has been repeatedly inspected; no method selection or tuning permitted',
        'Eligible overlapping windows are dependent observations; do not attach ordinary binomial CIs',
        'Top5 is joint pairs only, not independent marginal verb/noun prediction probabilities',
        'Internal single-video temporal AP is not the organizer benchmark',
        'Unannotated time is not verified absence of actions']}


def reliability_svg(reliability:dict)->str:
    """Offline SVG plot. Empty bins omitted; never impute correctness."""
    rows=[r for r in reliability['ten_bin_reliability'] if r['count']]
    if not rows:return ''
    def point(r,key):
        return f"{60+680*float(r['score_mean']):.1f},{220-170*float(r[key]):.1f}"
    diagonal='<line x1="60" y1="220" x2="740" y2="50" stroke="#94a3b8" stroke-dasharray="6 4"/>'
    symbols=''.join(f'<circle cx="{p.split(",")[0]}" cy="{p.split(",")[1]}" r="{3+min(8,r["count"])/4:.1f}" fill="#2563eb"/>' for r in rows for p in [point(r,'pair_agreement')])
    poly=' '.join(point(r,'pair_agreement') for r in rows)
    return ('<svg role="img" aria-label="Predicted top one score versus empirical pair correctness by score bin" viewBox="0 0 800 265">'
       '<rect x="59" y="49" width="683" height="172" fill="#f8fafc" stroke="#cbd5e1"/>'
       +diagonal+'<polyline points="'+poly+'" fill="none" stroke="#2563eb" stroke-width="3"/>'
       +symbols+'<text x="70" y="243" font-size="13">Model top-1 score →</text>'
       +'<text x="70" y="37" font-size="13">Empirical correctness (vertical axis)</text></svg>')


def confusion_svg(counts:dict)->str:
    order=('both correct','wrong noun only','wrong verb only','both verb and noun wrong')
    n=max(1,sum(counts.values()))
    parts=[]
    for i,k in enumerate(order):
        width=650*counts.get(k,0)/n
        parts.append(f'<text x="4" y="{30+49*i}" font-size="14">{html.escape(k)}</text>'
                     f'<rect x="4" y="{37+49*i}" width="{width:.2f}" height="15" fill="#2563eb" rx="3"/>'
                     f'<text x="{10+width:.2f}" y="{50+49*i}" font-size="12">{counts.get(k,0)}</text>')
    return '<svg role="img" aria-label="Correct and incorrect verb noun combinations" viewBox="0 0 760 230">'+''.join(parts)+'</svg>'

def dashboard(model:dict,supervised:dict|None)->str:
    def h(v):return html.escape(str(v),quote=True)
    style=('body{font:15px/1.6 system-ui;background:#f4f7fc;color:#192d43;margin:0}'
           'main{max-width:1150px;margin:32px auto;padding:0 20px}'
           'section{background:white;border:1px solid #d9e2ee;border-radius:12px;padding:24px;margin:18px 0}'
           'h1{font-size:28px}table{width:100%;border-collapse:collapse}td,th{padding:9px;border-bottom:1px solid #e3e9f0;text-align:left}th{background:#eef3fa}'
           '.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}.metric{border:1px solid #d9e2ee;padding:14px;border-radius:10px}'
           '.metric strong{display:block;font-size:24px}.notice{font-weight:600;color:#a33c1c}svg{max-width:100%;height:auto}')
    a=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ActionLens v0.14 ML statistics</title><style>',style,'</style></head><body><main>',
       '<h1>ActionLens · ML performance and error attribution</h1><p>Video '+h(model['video_id'])+' · model-only evidence with optional post-hoc annotation review</p>',
       '<section><h2>Model-only evidence (not accuracy)</h2><div class="grid">']
    for name,key in [('Top-1 mean score','top1_score_mean'),('Top-1 margin mean','top1_margin_mean'),('Unobserved top-5 tail mass','unobserved_tail_mass_mean'),('GPU video speed factor','video_seconds_per_wall_second')]:
        a.append('<div class="metric">'+h(name)+'<strong>'+h(model[key])+'</strong></div>')
    a+=['</div><h3>Frozen sequence candidate (GT-free)</h3><table><tr><th>Statistic</th><th>Value</th></tr>']
    a+=['<tr><td>'+h(k.replace('_',' '))+'</td><td>'+h(v)+'</td></tr>' for k,v in model['candidate'].items()]
    a+=['</table><p>No model retraining, no automatic selection. All checkpoints, model outputs and accepted highlights remain unchanged.</p></section>']
    if supervised:
        a+=['<section><h2>Exploratory annotated recognition</h2><p class="notice">Previously inspected P01_11, not held out; do not tune on this report.</p><div class="grid">']
        for name,value in [('Eligible midpoint clips',supervised['eligible_midpoint_windows']),('Top-1 pair agreement',supervised['original_top1_pair_agreement']),('Recoverable joint top-5',supervised['top5_pair_recoverable_fraction']),('Candidate pair agreement',supervised['frozen_candidate_recognition']['candidate_agreement'])]:
            a.append('<div class="metric">'+h(name)+'<strong>'+h(value)+'</strong></div>')
        a+=['</div><h3>Top-1 prediction error attribution</h3><table><tr><th>Type</th><th>Windows</th></tr>']
        a+=['<tr><td>'+h(k)+'</td><td>'+h(v)+'</td></tr>' for k,v in supervised['recognition_error_attribution'].items()]
        a+=['</table>'+confusion_svg(supervised['recognition_error_attribution'])+'<h3>Class-level performance</h3><table><tr><th>Task</th><th>Macro recall</th><th>Macro F1</th><th>Weighted F1</th></tr>']
        for name,data in supervised['clip_metrics'].items():
            a.append('<tr><td>'+h(name)+'</td><td>'+h(data['macro_recall'])+'</td><td>'+h(data['macro_f1'])+'</td><td>'+h(data['weighted_f1'])+'</td></tr>')
        a+=['</table><h3>Confidence score reliability (descriptive, not calibrated)</h3><table><tr><th>Bin</th><th>Count</th><th>Mean score</th><th>Empirical pair agreement</th></tr>']
        for r in supervised['reliability']['ten_bin_reliability']:
            a.append('<tr><td>'+h(r['bin'])+'</td><td>'+h(r['count'])+'</td><td>'+h(r['score_mean'])+'</td><td>'+h(r['pair_agreement'])+'</td></tr>')
        a+=['</table>'+reliability_svg(supervised['reliability'])+'<h3>Risk–coverage (retaining highest-score windows)</h3><table><tr><th>Retention</th><th>Count</th><th>Pair agreement</th><th>Error rate</th></tr>']
        for r in supervised['reliability']['selective_risk_coverage']:
            a.append('<tr><td>'+h(r['retention'])+'</td><td>'+h(r['kept'])+'</td><td>'+h(r['pair_agreement'])+'</td><td>'+h(r['error_rate'])+'</td></tr>')
        a+=['</table><h3>Frozen postprocessor comparison</h3><table><tr><th>Method</th><th>Intervals</th><th>Internal temporal mAP</th></tr>']
        for method in ('baseline','frozen_candidate'):
            r=supervised['temporal_detection'][method]
            a.append('<tr><td>'+h(method)+'</td><td>'+h(r['event_count'])+'</td><td>'+h(r['internal_map'])+'</td></tr>')
        a+=['</table><p>No postprocessor selected. A difference on one inspected video is not an unbiased performance improvement.</p></section>']
    else:
        a+=['<section><h2>Supervised evidence withheld</h2><p>Run the separate post-hoc command to calculate recognition and detection metrics; model-only generation never loads annotations.</p></section>']
    a+=['<section><h2>Interpretation safeguards</h2><p>Overlapping windows are dependent. Joint top-5 probabilities are truncated. The current TSM is not trained or fine-tuned here, and model score changes alone are not improved recognition.</p></section></main></body></html>']
    return ''.join(a)
