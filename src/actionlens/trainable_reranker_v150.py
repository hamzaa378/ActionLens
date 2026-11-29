"""ActionLens v0.15: train-only contextual top-5 reranker and independent DEV scoring.

This is a lightweight *learned postprocessor*, NOT fine-tuning the EPIC TSM
backbone, a replacement checkpoint, or an official benchmark. Never train on
P01_11 or EPIC_100_validation annotations. Decisions on dev data never update
weights, thresholds, or select a production winner.
"""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any
from .epic_selection_v090 import validate_full_windows
from .performance_v110 import _validated_topk, _gt_alignment
from .action_eval import detection_metrics, validate_predictions

PROTOCOL='ACTIONLENS_V150_TRAIN_ONLY_TOP5_RERANKER'
FEATURES=('log_joint_score','top1_flag','inverse_rank','prev_pair_top1','next_pair_top1',
          'prev_verb_top1','next_verb_top1','prev_noun_top1','next_noun_top1')
SEED=150
EPOCHS=90
LEARNING_RATE=.09
REGULARIZATION=.10
MIN_TRAIN_PARTICIPANTS=3
MIN_DEV_PARTICIPANTS=2

class TrainingProtocolError(ValueError):pass

def digest_bytes(data:bytes)->str:
    return hashlib.sha256(data).hexdigest()

def _sha(s:Any)->bool:
    return isinstance(s,str) and len(s)==64 and all(x in '0123456789abcdef' for x in s)

def _video_record(record:dict)->tuple[str,str]:
    if not isinstance(record,dict):raise TrainingProtocolError('Invalid video record')
    vid=record.get('video_id');pid=record.get('participant_id')
    if not isinstance(vid,str) or not isinstance(pid,str) or not vid or not pid or vid=='P01_11' or pid=='P01':
        raise TrainingProtocolError('Missing video/participant or prohibited inspected P01 participant')
    if (not all(x.isascii() and (x.isalnum() or x=='_') for x in vid) or
            not all(x.isascii() and x.isalnum() for x in pid) or vid.split('_')[0]!=pid):
        raise TrainingProtocolError('Video ID and participant ID mismatch')
    if not _sha(record.get('prediction_sha256')):raise TrainingProtocolError('Prediction SHA256 must be frozen')
    return vid,pid

def validate_protocol(protocol:dict)->dict:
    """Train/dev are drawn only from the official EPIC train partition; never eval on P01_11."""
    if not isinstance(protocol,dict) or protocol.get('protocol')!=PROTOCOL:
        raise TrainingProtocolError('Wrong training protocol')
    if protocol.get('annotations')!='EPIC_100_train.csv':
        raise TrainingProtocolError('Only EPIC_100_train.csv allowed for fitting and development')
    if protocol.get('frozen_before_annotations') is not True or protocol.get('automatic_promotion') is not False:
        raise TrainingProtocolError('Protocol must be frozen and must disable automatic promotion')
    if not _sha(protocol.get('checkpoint_sha256')):raise TrainingProtocolError('Missing model checkpoint SHA256')
    seen=set();groups={};out={}
    for split,min_participants in [('train',MIN_TRAIN_PARTICIPANTS),('development',MIN_DEV_PARTICIPANTS)]:
        items=protocol.get(split)
        if not isinstance(items,list) or not items:
            raise TrainingProtocolError(f'{split} video records required')
        pids=set()
        for item in items:
            vid,pid=_video_record(item)
            if vid in seen:raise TrainingProtocolError('Repeated video in protocol')
            seen.add(vid);pids.add(pid)
        if len(pids)<min_participants:
            raise TrainingProtocolError(f'{split} requires >={min_participants} distinct participants')
        groups[split]=pids;out[split]=sorted(items,key=lambda x:x['video_id'])
    if groups['train'] & groups['development']:
        raise TrainingProtocolError('Participant leakage between train and development')
    return out

def validate_report(report:dict, video_id:str, expected_digest:str|None=None)->list[dict]:
    rows,_,full=validate_full_windows(report)
    if not full or any(row['video_id']!=video_id for row in report['raw_windows']):
        raise TrainingProtocolError('Complete single-video EPIC model report required')
    _validated_topk(report['raw_windows'])
    if expected_digest is not None and report['model']['checkpoint_sha256']!=expected_digest:
        raise TrainingProtocolError('Inference checkpoint mismatch')
    return report['raw_windows']

def _pair(entry:dict)->tuple[int,int]:
    return int(entry['verb_class']),int(entry['noun_class'])

def candidate_features(rows:list[dict],index:int)->list[list[float]]:
    """Fixed annotation-free local descriptors for each of the five candidates."""
    now=rows[index];prev=rows[index-1] if index else None
    nxt=rows[index+1] if index+1<len(rows) else None
    score=[]
    for rank,item in enumerate(now['top5']):
        v,n=_pair(item)
        score.append([math.log(max(1e-12,float(item['confidence']))),float(rank==0),1/(rank+1),
              float(prev is not None and _pair(prev)==(v,n)),
              float(nxt is not None and _pair(nxt)==(v,n)),
              float(prev is not None and prev['verb_class']==v),
              float(nxt is not None and nxt['verb_class']==v),
              float(prev is not None and prev['noun_class']==n),
              float(nxt is not None and nxt['noun_class']==n)])
    return score

def make_examples(report:dict,gt:list,video_id:str)->tuple[list[dict],dict]:
    rows=validate_report(report,video_id)
    examples=[];stats={'total_windows':len(rows),'eligible':0,'unannotated':0,'conflicting':0,
                       'top5_recoverable':0,'outside_top5':0}
    for i,row in enumerate(rows):
        actual,reason=_gt_alignment(row,gt)
        if actual is None:
            stats['unannotated' if reason=='unannotated' else 'conflicting']+=1;continue
        stats['eligible']+=1
        truepair=(actual.verb_class,actual.noun_class)
        labels=[j for j,t in enumerate(row['top5']) if _pair(t)==truepair]
        if not labels:
            stats['outside_top5']+=1
            continue
        stats['top5_recoverable']+=1
        examples.append({'video_id':video_id,'window_index':i,'gold_rank':labels[0],
                         'candidate_features':candidate_features(rows,i)})
    if stats['eligible']!=stats['top5_recoverable']+stats['outside_top5']:
        raise TrainingProtocolError('Label accounting failure')
    return examples,stats

def _softmax(logits:list[float])->list[float]:
    peak=max(logits);a=[math.exp(x-peak) for x in logits];s=sum(a)
    return [x/s for x in a]

def score_candidates(feature_vectors:list[list[float]],weights:list[float])->list[float]:
    if len(weights)!=len(FEATURES) or not all(math.isfinite(float(x)) for x in weights):
        raise TrainingProtocolError('Invalid learned feature weights')
    return [sum(f*w for f,w in zip(vector,weights)) for vector in feature_vectors]

def train_reranker(examples:list[dict])->tuple[list[float],dict]:
    """Deterministic regularized softmax cross-entropy; fixed hyperparameters.

    Only examples with a GT pair among the top five have an attainable target.
    The training summary still accounts for unattainable annotated windows.
    """
    if len(examples)<15:raise TrainingProtocolError('At least 15 top-five-recoverable training windows required')
    # Prior favors original model rankings; learning is regularized toward it.
    prior=[1.0,.45,.07,0.,0.,0.,0.,0.,0.]
    weight=prior[:];history=[]
    for epoch in range(EPOCHS):
        gradients=[0.]*len(FEATURES);loss=0.
        for example in examples:
            feat=example['candidate_features'];truth=example['gold_rank']
            if len(feat)!=5 or not 0<=truth<5:raise TrainingProtocolError('Invalid ranked training example')
            probs=_softmax(score_candidates(feat,weight))
            loss-=math.log(max(probs[truth],1e-12))
            for j,vector in enumerate(feat):
                delta=probs[j]-float(j==truth)
                for k,value in enumerate(vector):gradients[k]+=delta*value
        scale=1/len(examples)
        for k in range(len(weight)):
            regularized=gradients[k]*scale+REGULARIZATION*(weight[k]-prior[k])
            weight[k]-=LEARNING_RATE*max(-8.,min(8.,regularized))
        if epoch in (0,9,29,EPOCHS-1):history.append({'epoch':epoch+1,'mean_nll_before_update':round(loss*scale,6)})
    return [round(v,10) for v in weight],{'examples':len(examples),'epochs':EPOCHS,
                                          'learning_rate':LEARNING_RATE,'l2_to_prior':REGULARIZATION,
                                          'loss_history':history}

def decode(report:dict,weights:list[float])->dict:
    rows=validate_report(report,report['raw_windows'][0]['video_id'])
    out=[]
    for i,row in enumerate(rows):
        vectors=candidate_features(rows,i)
        scores=score_candidates(vectors,weights)
        rank=max(range(len(scores)),key=lambda r:(scores[r],-r))
        selected=row['top5'][rank]
        out.append({'window_index':i,'verb_class':selected['verb_class'],'noun_class':selected['noun_class'],
                    'original_top5_rank':rank+1,'original_model_score':float(selected['confidence'])})
    return {'video_id':rows[0]['video_id'],'windows':out,
            'changed_windows':sum((_pair(r)!=_pair(p)) for r,p in zip(rows,out)),
            'model_outputs_unchanged':True,'trained_model_only':True}

def decoded_events(report:dict,decoded:dict)->list[dict]:
    windows=report['raw_windows'];duration=float(report['model']['video_duration'])
    if len(windows)!=len(decoded['windows']):raise TrainingProtocolError('Decoded window count mismatch')
    events=[]
    for i,(source,row) in enumerate(zip(windows,decoded['windows'])):
        if _pair(row) not in [_pair(t) for t in source['top5']]:raise TrainingProtocolError('Decoded pair not in top five')
        start=max(0.,(float(source['window_start'])+float(source['window_end']))/2-1.)
        if i+1<len(windows):
            nxt=windows[i+1];end=min(duration,(float(nxt['window_start'])+float(nxt['window_end']))/2-1.)
        else:end=duration
        end=max(start+1e-6,end)
        pair=_pair(row);score=row['original_model_score']
        if events and _pair(events[-1])==pair and abs(events[-1]['end']-start)<.0001:
            old=events[-1];oldspan=old['end']-old['start'];newspan=end-start
            old['confidence']=(old['confidence']*oldspan+score*newspan)/(oldspan+newspan)
            old['end']=end
        else: events.append({'video_id':decoded['video_id'],'verb_class':pair[0],'noun_class':pair[1],
                            'start':start,'end':end,'confidence':score})
    events=[{**e,'confidence':round(e['confidence'],8)} for e in events]
    return validate_predictions(events,video_id=decoded['video_id'],duration=duration)

def evaluate_development(report:dict,gt:list,decoded:dict)->dict:
    rows=validate_report(report,decoded['video_id']);counts={'eligible':0,'baseline_correct':0,
            'candidate_correct':0,'corrected':0,'introduced_errors':0,'top5_recoverable':0}
    for row,pred in zip(rows,decoded['windows']):
        g,_=_gt_alignment(row,gt)
        if g is None:continue
        counts['eligible']+=1;expected=(g.verb_class,g.noun_class)
        original=_pair(row)==expected;new=_pair(pred)==expected
        counts['baseline_correct']+=int(original);counts['candidate_correct']+=int(new)
        counts['corrected']+=int(new and not original);counts['introduced_errors']+=int(original and not new)
        counts['top5_recoverable']+=int(expected in [_pair(t) for t in row['top5']])
    if not counts['eligible']:raise TrainingProtocolError('No eligible development windows')
    counts['baseline_pair_agreement']=round(counts['baseline_correct']/counts['eligible'],6)
    counts['candidate_pair_agreement']=round(counts['candidate_correct']/counts['eligible'],6)
    counts['delta_pair_agreement']=round((counts['candidate_correct']-counts['baseline_correct'])/counts['eligible'],6)
    counts['baseline_internal_map']=round(detection_metrics(gt,report['event_predictions'])['mean_map'],6)
    counts['candidate_internal_map']=round(detection_metrics(gt,decoded_events(report,decoded))['mean_map'],6)
    counts['delta_internal_map']=round(counts['candidate_internal_map']-counts['baseline_internal_map'],6)
    return counts

def summarize_by_participant(rows:list[dict])->dict:
    """Group by participant, not overlapping windows; no unjustified CI for tiny N."""
    if not rows:raise TrainingProtocolError('Missing development evaluation')
    groups=defaultdict(list)
    for row in rows:groups[row['participant_id']].append(row)
    by_group={pid:{k:round(mean(r[k] for r in rs),6) for k in
        ('baseline_pair_agreement','candidate_pair_agreement','delta_pair_agreement',
         'baseline_internal_map','candidate_internal_map','delta_internal_map')}
        for pid,rs in sorted(groups.items())}
    result={'participant_groups':len(groups),'per_group':by_group,
            'mean_delta_pair_agreement':round(mean(v['delta_pair_agreement'] for v in by_group.values()),6),
            'mean_delta_internal_map':round(mean(v['delta_internal_map'] for v in by_group.values()),6),
            'confidence_interval':None,'promoted_to_production':False,
            'note':'Development participants only; not an independent final held-out test.'}
    return result

def report_fingerprint(report:dict)->str:
    return digest_bytes((json.dumps(report,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode('utf-8'))

# Distinct, training-only probability-of-correctness model. These probabilities
# describe empirical top-1 correctness and MUST NOT replace EPIC action scores.
CAL_FEATURES=('top1_score','top1_minus_top2','top5_mass','prev_top1_match','next_top1_match')
CAL_EPOCHS=100

def correctness_features(rows:list[dict],i:int)->list[float]:
    row=rows[i];top=row['top5'];pair=_pair(row)
    return [float(row['confidence']),float(top[0]['confidence']-top[1]['confidence']),
            sum(float(r['confidence']) for r in top),
            float(i>0 and _pair(rows[i-1])==pair),
            float(i+1<len(rows) and _pair(rows[i+1])==pair)]

def correctness_samples(report:dict,gt:list,video_id:str)->list[dict]:
    rows=validate_report(report,video_id);result=[]
    for i,row in enumerate(rows):
        actual,_=_gt_alignment(row,gt)
        if actual is None:continue
        correct=int(_pair(row)==(actual.verb_class,actual.noun_class))
        result.append({'label':correct,'features':correctness_features(rows,i),
                      'source_score':float(row['confidence'])})
    return result

def _sigmoid(x:float)->float:
    if x<0:
        e=math.exp(max(-700.,x));return e/(1+e)
    return 1/(1+math.exp(-min(700.,x)))

def fit_correctness_calibrator(examples:list[dict])->tuple[list[float],dict]:
    if len(examples)<15:raise TrainingProtocolError('Calibrator needs >=15 eligible train windows')
    if len({q['label'] for q in examples})<2:
        # A training set containing only correct OR only wrong predictions cannot
        # fit a meaningful correctness calibrator: fail rather than mislead.
        raise TrainingProtocolError('Calibrator requires both correct and incorrect examples')
    weights=[0.]*(1+len(CAL_FEATURES))
    for _ in range(CAL_EPOCHS):
        grad=[0.]*len(weights)
        for row in examples:
            x=[1.]+row['features']
            error=_sigmoid(sum(a*b for a,b in zip(weights,x)))-row['label']
            for j,v in enumerate(x):grad[j]+=error*v
        n=len(examples)
        for j in range(len(weights)):
            shrink=.02*weights[j] if j else 0.
            weights[j]-=.25*(grad[j]/n+shrink)
    return [round(x,10) for x in weights],{'samples':len(examples),
           'train_correct':sum(row['label'] for row in examples),'epochs':CAL_EPOCHS,
           'l2':.02,'learning_rate':.25,'probability_semantics':'probability top1 pair is correct, NOT action probability'}

def calibrated_correctness(features:list[float],weights:list[float])->float:
    if len(features)!=len(CAL_FEATURES) or len(weights)!=len(CAL_FEATURES)+1:
        raise TrainingProtocolError('Wrong calibrator feature count')
    if not all(math.isfinite(float(z)) for z in features+weights):
        raise TrainingProtocolError('Nonfinite calibrator input')
    return _sigmoid(weights[0]+sum(w*f for w,f in zip(weights[1:],features)))

def calibration_metrics(rows:list[dict],weights:list[float])->dict:
    if not rows:raise TrainingProtocolError('No development samples for calibration')
    expected=[r['label'] for r in rows]
    original=[r['source_score'] for r in rows]
    calibrated=[calibrated_correctness(r['features'],weights) for r in rows]
    def metric(scores):
        n=len(scores);bins=[]
        for b in range(10):
            group=[i for i,s in enumerate(scores) if min(9,int(s*10))==b]
            if group:
                a=mean(scores[i] for i in group);c=mean(expected[i] for i in group)
                bins.append({'bin':b,'count':len(group),'mean_predicted':round(a,6),
                             'empirical_correctness':round(c,6)})
            else:bins.append({'bin':b,'count':0,'mean_predicted':None,'empirical_correctness':None})
        return {'binary_brier':round(mean((s-y)**2 for s,y in zip(scores,expected)),6),
                'ten_bin_ece':round(sum(r['count']*abs(r['mean_predicted']-r['empirical_correctness']) for r in bins if r['count'])/n,6),
                'reliability_bins':bins}
    return {'eligible':len(rows),'raw_top1_score_as_correctness_proxy':metric(original),
            'trained_correctness_calibrator':metric(calibrated),
            'does_not_change_action_predictions':True,
            'warning':'Only trained on EPIC_100_train groups. Development is not a final independent test; scores can worsen.'}
