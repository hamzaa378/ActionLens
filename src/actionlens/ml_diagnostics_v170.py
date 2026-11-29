"""v0.17 development-evidence triage and TRAIN-participant-only model ablations.

Never use development annotations to fit/tune a model. No production promotion,
TSM finetuning, official benchmark claims or overlap-window confidence intervals.
"""
from __future__ import annotations
from collections import defaultdict
from math import exp, log, isfinite
from statistics import mean
from typing import Any

from .trainable_reranker_v150 import (
    FEATURES, EPOCHS, LEARNING_RATE, REGULARIZATION, TrainingProtocolError,
    train_reranker, decode, evaluate_development, fit_correctness_calibrator,
    correctness_samples, calibration_metrics, make_examples,
)

REVIEW_STATUS='SMALL_DEVELOPMENT_GAIN_NOT_INDEPENDENT_NOT_PROMOTED'
ABLATION_STATUS='TRAIN_PARTICIPANT_LOPO_DIAGNOSTIC_NOT_MODEL_PROMOTION'
PRIOR=[1.0,.45,.07,0.,0.,0.,0.,0.,0.]


def _number(x:Any)->float:
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not isfinite(x):
        raise TrainingProtocolError('Expected finite numeric metric')
    return float(x)


def development_review(dev:dict,fit:dict)->dict:
    """Read *frozen reports*, never annotations or model weights."""
    if not isinstance(dev,dict) or not isinstance(fit,dict):
        raise TrainingProtocolError('Fitted and development JSON objects required')
    if dev.get('status')!='DEVELOPMENT_ONLY_NOT_HELDOUT_OR_OFFICIAL_SCORE':
        raise TrainingProtocolError('Frozen development report status required')
    if fit.get('status')!='TRAIN_FIT_ONLY_NO_DEV_EVIDENCE':
        raise TrainingProtocolError('Frozen train-fit report status required')
    if dev.get('protocol_sha256')!=fit.get('protocol_sha256'):
        raise TrainingProtocolError('Fit and development protocols do not match')
    if dev.get('automatic_promotion') is not False or dev.get('original_tsm_outputs_modified') is not False:
        raise TrainingProtocolError('Unsafe or automatically promoted development run')
    rows=dev.get('per_video')
    if not isinstance(rows,list) or len(rows)<2:raise TrainingProtocolError('Two or more development videos required')
    seen=set();n=base=candidate=corrected=introduced=0
    calib_original=calib_fit=0.0
    per_video=[]
    for row in rows:
        vid=row.get('video_id');pid=row.get('participant_id')
        if not isinstance(vid,str) or not isinstance(pid,str) or not vid.startswith(pid+'_') or pid=='P01' or pid in seen:
            raise TrainingProtocolError('Missing, duplicated or forbidden dev participant')
        seen.add(pid)
        k=row.get('eligible');b=row.get('baseline_correct');c=row.get('candidate_correct')
        fix=row.get('corrected');err=row.get('introduced_errors')
        if not all(isinstance(x,int) and not isinstance(x,bool) for x in (k,b,c,fix,err)) or not (0<k and 0<=b<=k and 0<=c<=k and 0<=fix<=k and 0<=err<=k):
            raise TrainingProtocolError('Invalid development count')
        if c-b != fix-err:raise TrainingProtocolError('Corrections do not reconcile with correct-pair totals')
        cb=row.get('calibration')
        if not isinstance(cb,dict) or cb.get('eligible')!=k:
            raise TrainingProtocolError('Calibration count mismatch')
        raw=cb['raw_top1_score_as_correctness_proxy'];trained=cb['trained_correctness_calibrator']
        br=_number(raw['binary_brier']);bt=_number(trained['binary_brier'])
        for value in (br,bt):
            if not 0<=value<=1:raise TrainingProtocolError('Brier score out of range')
        n+=k;base+=b;candidate+=c;corrected+=fix;introduced+=err
        calib_original+=br*k;calib_fit+=bt*k
        per_video.append({
          'video_id':vid,'participant_id':pid,'eligible':k,
          'baseline_correct':b,'candidate_correct':c,
          'corrected_errors':fix,'introduced_errors':err,
          'baseline_pair_agreement':round(b/k,6),'reranker_pair_agreement':round(c/k,6),
          'delta_pair_agreement':round((c-b)/k,6),
          'baseline_internal_map':_number(row['baseline_internal_map']),
          'candidate_internal_map':_number(row['candidate_internal_map']),
          'delta_internal_map':round(_number(row['candidate_internal_map'])-_number(row['baseline_internal_map']),6),
          'raw_correctness_brier':br,'trained_correctness_brier':bt,
          'delta_brier':round(bt-br,6)})
    if len(seen)<2:raise TrainingProtocolError('Development has fewer than two participant groups')
    group=dev.get('grouped_results',{})
    if group.get('promoted_to_production') is not False or group.get('participant_groups')!=len(seen) or group.get('confidence_interval') is not None:
        raise TrainingProtocolError('Development grouped report integrity failure')
    return {
      'release':'0.17.0','status':REVIEW_STATUS,'source_protocol_sha256':dev['protocol_sha256'],
      'participant_groups':len(seen),'eligible_windows':n,
      'pooled_original_pair_agreement':round(base/n,6),
      'pooled_candidate_pair_agreement':round(candidate/n,6),
      'pooled_delta_pair_agreement':round((candidate-base)/n,6),
      'corrected_errors':corrected,'introduced_errors':introduced,
      'net_corrections':corrected-introduced,
      'equal_participant_mean_delta_pair_agreement':round(mean(r['delta_pair_agreement'] for r in per_video),6),
      'equal_participant_mean_delta_internal_map':round(mean(r['delta_internal_map'] for r in per_video),6),
      'pooled_original_binary_brier':round(calib_original/n,6),
      'pooled_trained_binary_brier':round(calib_fit/n,6),
      'pooled_brier_difference':round((calib_fit-calib_original)/n,6),
      'per_participant':per_video,
      'training_eligible_windows':fit['training_data']['eligible'],
      'training_top5_recoverable':fit['training_data']['recoverable'],
      'training_top5_outside':fit['training_data']['outside_top5'],
      'training_video_imbalance':[
           {'video_id':r['video_id'],'eligible':r['eligible'],
            'recoverable':r['top5_recoverable']} for r in fit['training_data']['per_video']],
      'independent_test':False,'valid_confidence_interval':None,
      'automatic_promotion':False,'pretrained_tsm_modified':False,
      'caution':['Only 2 inspected development participants; no independent benchmark or statistical significance claim',
                 'P05/P06 development metrics MUST NOT be used to tune weights, hyperparameters or choose a winner',
                 'Original EPIC backbone itself saw EPIC train data during pretraining',
                 'Brier is correctness-proxy Brier, not full action-class probability calibration'],
    }


def _softmax(v:list[float])->list[float]:
    mx=max(v);scaled=[exp(x-mx) for x in v];s=sum(scaled)
    return [x/s for x in scaled]


def participant_balanced_fit(group_examples:dict[str,list[dict]])->tuple[list[float],dict]:
    """Fixed train-only per-participant normalized softmax fitting.

    This candidate is *not* trained on development participants or promoted.
    Hyperparameters are identical to v0.15, only group weighting changes.
    """
    if len(group_examples)<2:raise TrainingProtocolError('At least two training participants required')
    for pid,rows in group_examples.items():
        if not rows or not isinstance(pid,str) or pid=='P01':
            raise TrainingProtocolError('Missing or invalid training participant examples')
    if sum(map(len,group_examples.values()))<15:
        raise TrainingProtocolError('At least 15 recoverable training windows required')
    # Every participant contributes equal total gradient mass, regardless of video length.
    entries=[(x,1.0/(len(group_examples)*len(rows))) for pid,rows in sorted(group_examples.items()) for x in rows]
    weights=PRIOR[:];hist=[]
    for epoch in range(EPOCHS):
        grad=[0.0]*len(FEATURES);loss=0.0
        for x,mass in entries:
            feat=x['candidate_features'];gold=x['gold_rank']
            if len(feat)!=5 or gold not in range(5) or any(len(y)!=len(FEATURES) for y in feat):
                raise TrainingProtocolError('Invalid training feature shape')
            logits=[sum(w*f for w,f in zip(weights,fv)) for fv in feat]
            probs=_softmax(logits)
            loss+=-log(max(probs[gold],1.e-12))*mass
            for j,fv in enumerate(feat):
                diff=(probs[j]-int(j==gold))*mass
                for k,v in enumerate(fv):grad[k]+=diff*v
        for k in range(len(weights)):
            v=grad[k]+REGULARIZATION*(weights[k]-PRIOR[k]);weights[k]-=LEARNING_RATE*max(-8.,min(8.,v))
        if epoch in (0,9,29,EPOCHS-1):hist.append({'epoch':epoch+1,'weighted_mean_nll_before_update':round(loss,6)})
    return [round(w,10) for w in weights],{'training_participants':len(group_examples),
             'training_windows':len(entries),'group_weighting':'equal_participant_total_weight',
             'epochs':EPOCHS,'learning_rate':LEARNING_RATE,'l2_to_prior':REGULARIZATION,'loss_history':hist}


def rank_only_ablation(examples:list[dict])->tuple[list[float],dict]:
    """Train-only rank/score-only comparator with context weights held at zero."""
    # Reuse original fixed optimizer but remove neighbor context for every train example.
    compressed=[]
    for e in examples:
        copied={**e,'candidate_features':[v[:3]+[0.0]*(len(FEATURES)-3) for v in e['candidate_features']]}
        compressed.append(copied)
    w,info=train_reranker(compressed)
    w[3:]=[0.0]*(len(FEATURES)-3)
    return w,{**info,'feature_ablation':'rank_score_only'}


def lopo_train_participants(train_data:dict[str,tuple[dict,list]])->dict:
    """Evaluate three frozen strategies on TRAIN groups only; P05/P06 never read.

    train_data maps participant -> (full original EPIC TSM report, train GT actions).
    The caller must prevalidate source hashes, official train split and participant IDs.
    """
    if not isinstance(train_data,dict) or len(train_data)<3:
        raise TrainingProtocolError('At least three train-split participant groups required')
    if any(not pid.startswith('P') or pid=='P01' for pid in train_data):
        raise TrainingProtocolError('No P01, or invalid train participant ID')
    prepared={}
    for pid,(report,gt) in sorted(train_data.items()):
        vid=report['raw_windows'][0]['video_id']
        if vid.split('_')[0]!=pid:
            raise TrainingProtocolError('Train participant/report mismatch')
        ex,stats=make_examples(report,gt,vid)
        prepared[pid]={'examples':ex,'stats':stats,'report':report,'gt':gt,'vid':vid}
    folds=[]
    for held in sorted(train_data):
        others={p:prepared[p]['examples'] for p in sorted(prepared) if p!=held}
        all_examples=[ex for xs in others.values() for ex in xs]
        if len(all_examples)<15:
            raise TrainingProtocolError('Insufficient training-only fold data')
        original,orig_info=train_reranker(all_examples)
        balanced,bal_info=participant_balanced_fit(others)
        rank,rank_info=rank_only_ablation(all_examples)
        report=prepared[held]['report'];gt=prepared[held]['gt']
        variants={}
        for name,weights in (('original_v150_9_feature',original),('balanced_9_feature',balanced),('rank_score_only',rank)):
            stats=evaluate_development(report,gt,decode(report,weights))
            variants[name]={k:stats[k] for k in (
                'eligible','baseline_correct','candidate_correct','corrected','introduced_errors',
                'baseline_pair_agreement','candidate_pair_agreement','delta_pair_agreement',
                'baseline_internal_map','candidate_internal_map','delta_internal_map')}
        folds.append({'train_participants':sorted(others),'train_recoverable_windows':len(all_examples),
                      'heldout_train_participant':held,'heldout_train_video':prepared[held]['vid'],
                      'heldout_top5_recoverable':prepared[held]['stats']['top5_recoverable'],
                      'strategies':variants,'training_reproducibility':{
                         'original_epoch_count':orig_info['epochs'],
                         'balanced_group_count':bal_info['training_participants'],
                         'rank_score_only_epoch_count':rank_info['epochs']}})
    agg={}
    for name in ('original_v150_9_feature','balanced_9_feature','rank_score_only'):
        vals=[f['strategies'][name] for f in folds]
        agg[name]={
            'mean_participant_delta_pair_agreement':round(mean(v['delta_pair_agreement'] for v in vals),6),
            'mean_participant_delta_internal_map':round(mean(v['delta_internal_map'] for v in vals),6),
            'total_corrected':sum(v['corrected'] for v in vals),
            'total_introduced':sum(v['introduced_errors'] for v in vals),
            'groups_improved_pair_agreement':sum(v['delta_pair_agreement']>0 for v in vals),
            'groups_worsened_pair_agreement':sum(v['delta_pair_agreement']<0 for v in vals)}
    return {'release':'0.17.0','status':ABLATION_STATUS,'source_split':'EPIC_100_train.csv',
      'train_only_participants':sorted(train_data),'train_only_folds':folds,
      'aggregates':agg,'selected_method':None,'trained_production_model':False,
      'development_participants_loaded':False,'confidence_interval':None,
      'caution':['Training-only leave-one-participant-out ablations: no independent generalization claim',
                'Do not select the best method here and call P05/P06 independent test',
                'A stronger TSM backbone may be required for out-of-top-five recognition errors']}
