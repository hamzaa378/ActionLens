"""ActionLens v0.19: immutable head-failure postmortem and TRAIN-only LOPO plan.

The 2026-11-24 P05/P06 head-only evaluation has already been inspected. This
module NEVER uses those labels to fit, select, or tune a new candidate. Its
read-only postmortem accepts their *existing* evaluation receipt solely to
explain the observed failure. New experiments are locked to P02/P03/P04.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import hashlib
import json
import math

from .model_improvement_v180 import (
    ImprovementError, frozen_protocol, training_evidence, training_plan,
    verify_frozen_plan, candidate_path, evidence_path, digest_dict,
    MAX_CLIP_SECONDS, select_clips,
)
from .training_cohort_v160 import CHECKPOINT_REL, ANNOTATION_REL, PROTOCOL_REL, file_digest, read_json

RELEASE = '0.19.0'
FOLDS = ('P02', 'P03', 'P04')
MAX_BALANCED_CLIPS = 96
LOPO_EPOCHS = 1
LOPO_LR = 0.00001
LOPO_WEIGHT_DECAY = 0.0001
LOPO_LABEL_SMOOTHING = 0.1
LOPO_L2_ANCHOR = 0.05
LOPO_SEED = 190
PLAN_REL = Path('reports/v190/train_only_lopo_head_plan.json')
DIAGNOSTIC_REL = Path('reports/v190/head_failure_postmortem.json')
TRAIN_COVERAGE_REL = Path('reports/v190/training_coverage_and_bias.json')


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ImprovementError(name+' must be finite numeric')
    try: result = float(value)
    except (TypeError, ValueError) as exc: raise ImprovementError(name+' missing or nonnumeric') from exc
    if not math.isfinite(result): raise ImprovementError(name+' nonfinite')
    return result


def _head_record_paths(root:Path, head_plan:dict)->tuple[Path,Path,Path]:
    from .model_improvement_v180 import evidence_path
    fit = evidence_path(root,head_plan)
    dev = root/'reports/v180'/('head_dev_'+digest_dict(head_plan)[:16]+'.json')
    weight = candidate_path(root,head_plan)
    return fit,dev,weight


def read_only_failure_postmortem(root: Path)->dict:
    """Verify existing v0.18 evidence; do not read development labels or infer anew."""
    prior_path=root/'reports/v180/tsm_head_training_plan.json'
    if not prior_path.is_file():raise ImprovementError('v0.18 locked training plan missing')
    plan=read_json(prior_path)
    verify_frozen_plan(root,plan)
    fit_path,dev_path,weight=_head_record_paths(root,plan)
    if not (fit_path.is_file() and dev_path.is_file() and weight.is_file()):
        raise ImprovementError('Native v0.18 training, weights and P05/P06 one-shot evidence required')
    fit,dev=read_json(fit_path),read_json(dev_path)
    h=digest_dict(plan)
    if (fit.get('plan_sha256')!=h or dev.get('plan_sha256')!=h or
        fit.get('status')!='NATIVE_HEAD_ONLY_FITTED_NOT_PROMOTED' or
        dev.get('status')!='HEAD_ONLY_DEVELOPMENT_ONE_SHOT_NOT_INDEPENDENT_NOT_PROMOTED' or
        fit.get('candidate_head_sha256')!=file_digest(weight) or
        dev.get('candidate_head_sha256')!=file_digest(weight) or
        fit.get('base_checkpoint_sha256')!=file_digest(root/CHECKPOINT_REL) or
        fit.get('automatic_promotion') is not False or dev.get('automatic_promotion') is not False):
        raise ImprovementError('Old native head evidence or checkpoint provenance mismatch')
    history=fit.get('train_history')
    if not isinstance(history,list) or len(history)!=2 or any(row.get('train_clip_count')!=96 for row in history):
        raise ImprovementError('Two-epoch 96-clip training evidence not as expected')
    losses=[_finite(row.get('mean_train_verb_plus_noun_cross_entropy'),'epoch loss') for row in history]
    entries=dev.get('per_video')
    if not isinstance(entries,list) or {x.get('video_id') for x in entries}!={'P05_01','P06_01'}:
        raise ImprovementError('Read-only development evidence must contain exactly P05_01 and P06_01')
    summary=[]
    for row in sorted(entries,key=lambda x:x['video_id']):
        n=int(row['eligible_midpoint_windows']); cb=int(row['baseline_correct']); cc=int(row['candidate_correct'])
        corrected=int(row['corrected_errors']); introduced=int(row['introduced_errors'])
        if not 0<n and 0<=cb<=n and 0<=cc<=n and 0<=corrected<=n and 0<=introduced<=n:
            raise ImprovementError('Invalid per-video counts')
        if cc-cb!=corrected-introduced:raise ImprovementError('Per-video correct-pair accounting mismatch')
        delta=(cc-cb)/n
        if abs(_finite(row['delta_pair_agreement'],'pair delta')-delta)>2e-6:
            raise ImprovementError('Per-video pair agreement differs from counts')
        dm=_finite(row['delta_internal_temporal_map'],'mAP delta')
        if abs(dm-(_finite(row['candidate_internal_temporal_map'],'candidate mAP')-_finite(row['baseline_internal_temporal_map'],'baseline mAP')))>2e-6:
            raise ImprovementError('Per-video temporal mAP delta is inconsistent')
        summary.append({'video_id':row['video_id'],'eligible_midpoint_windows':n,'original_correct':cb,
                        'head_correct':cc,'corrected':corrected,'introduced':introduced,
                        'delta_pair_agreement':round(delta,6),'delta_internal_temporal_map':round(dm,6)})
    paired=sum(x['delta_pair_agreement'] for x in summary)/2
    maps=sum(x['delta_internal_temporal_map'] for x in summary)/2
    if abs(paired-_finite(dev.get('mean_participant_delta_pair_agreement'),'mean pair delta'))>2e-6 or abs(maps-_finite(dev.get('mean_participant_delta_internal_temporal_map'),'mean mAP delta'))>2e-6:
        raise ImprovementError('Participant mean mismatch')
    return {'release':RELEASE,'status':'HEAD_ONLY_DETERIORATION_CONFIRMED_READ_ONLY',
            'original_head_candidate_promoted':False,'dev_repeated_or_refitted':False,
            'development_labels_opened':False,'independent_test':False,
            'plan_sha256':h,'fit_evidence_sha256':file_digest(fit_path),
            'dev_evidence_sha256':file_digest(dev_path),'candidate_head_sha256':file_digest(weight),
            'pretrained_checkpoint_sha256':file_digest(root/CHECKPOINT_REL),
            'training_clips':sum(v['selected_count'] for v in plan['train_video_clips']),
            'epochs':len(history),'mean_training_loss_by_epoch':losses,
            'mean_training_loss_change':round(losses[1]-losses[0],6),
            'per_video':summary,'mean_participant_pair_delta':round(paired,6),
            'mean_participant_temporal_map_delta':round(maps,6),
            'net_corrected':sum(x['corrected']-x['introduced'] for x in summary),
            'assessment':'NOT_PROMOTED; preserved base TSM; trimmed-only adaptation failed on frozen sliding-window dev comparison',
            'caution':['P05/P06 were inspected; do not use their metrics to choose future hyperparameters',
                       'Train loss decreasing is not evidence of better unseen recognition',
                       'The original TSM was already pretrained on EPIC training participants']}


def _eligible_trimmed(actions:list)->list:
    return [a for a in sorted(actions,key=lambda t:(t.start,t.end,t.narration_id))
            if a.end>a.start and 0<=a.start and a.end-a.start<=MAX_CLIP_SECONDS
            and 0<=a.verb_class<97 and 0<=a.noun_class<300]


def balanced_clip_selection(actions:list, max_clips:int=MAX_BALANCED_CLIPS)->list[dict]:
    """Deterministic class-diverse sampling using TRAIN labels only, never performance.

    Round robin across joint classes ensures that a class with many actions
    cannot consume the entire 96-item budget before rare classes are visited.
    """
    if isinstance(max_clips,bool) or not isinstance(max_clips,int) or not 1<=max_clips<=256:
        raise ImprovementError('max_clips must be an integer from 1 to 256')
    eligible=_eligible_trimmed(actions)
    if not eligible:raise ImprovementError('No valid trimmed train clips')
    groups=defaultdict(list)
    for a in eligible:groups[(a.verb_class,a.noun_class)].append(a)
    # Most rare pairs first; all source values originate from train labels.
    keys=sorted(groups,key=lambda k:(len(groups[k]),k[0],k[1]))
    picked=[];level=0
    while len(picked)<min(max_clips,len(eligible)):
        did_any=False
        for key in keys:
            if level<len(groups[key]):
                picked.append(groups[key][level]);did_any=True
                if len(picked)>=max_clips:break
        if not did_any:break
        level+=1
    if len({a.narration_id for a in picked})!=len(picked):
        raise ImprovementError('Duplicate narration IDs in balanced clips')
    return [{'video_id':a.video_id,'narration_id':a.narration_id,
             'start':a.start,'end':a.end,'verb_class':a.verb_class,'noun_class':a.noun_class}
            for a in picked]


def _classes(actions:list, verb:bool=False, noun:bool=False)->set:
    if verb:return {a['verb_class'] for a in actions}
    if noun:return {a['noun_class'] for a in actions}
    return {(a['verb_class'],a['noun_class']) for a in actions}


def class_coverage_atlas(root:Path)->dict:
    proto,reports=training_evidence(root)
    prior=read_json(root/'reports/v180/tsm_head_training_plan.json')
    verify_frozen_plan(root,prior)
    rows=[];trainall=[];oldall=[];newall=[]
    for vid,(report,gt) in sorted(reports.items()):
        eligible=_eligible_trimmed(gt)
        old=next(x['selected_clips'] for x in prior['train_video_clips'] if x['video_id']==vid)
        new=balanced_clip_selection(gt)
        available=[{'video_id':a.video_id,'narration_id':a.narration_id,
                    'start':a.start,'end':a.end,'verb_class':a.verb_class,'noun_class':a.noun_class} for a in eligible]
        if not {x['narration_id'] for x in old} <= {x['narration_id'] for x in available}:
            raise ImprovementError('Original training plan contains invalid clips')
        trainall+=available;oldall+=old;newall+=new
        rows.append({'video_id':vid,'participant_id':vid[:3],
                     'trimmed_actions_available':len(eligible),'original_selected':len(old),
                     'expanded_selected':len(new),'available_joint_classes':len(_classes(available)),
                     'original_joint_classes':len(_classes(old)),
                     'expanded_joint_classes':len(_classes(new)),
                     'original_verb_classes':len(_classes(old,verb=True)),
                     'expanded_verb_classes':len(_classes(new,verb=True)),
                     'original_noun_classes':len(_classes(old,noun=True)),
                     'expanded_noun_classes':len(_classes(new,noun=True))})
    return {'release':RELEASE,'status':'TRAIN_ONLY_COVERAGE_NO_DEV_LABELS',
            'videos':rows,'all_available_trimmed_clips':len(trainall),
            'original_total_clips':len(oldall),'expanded_total_clips':len(newall),
            'available_joint_pairs':len(_classes(trainall)),
            'original_joint_pairs':len(_classes(oldall)),
            'expanded_joint_pairs':len(_classes(newall)),
            'available_verbs':len(_classes(trainall,verb=True)),
            'original_verbs':len(_classes(oldall,verb=True)),
            'expanded_verbs':len(_classes(newall,verb=True)),
            'available_nouns':len(_classes(trainall,noun=True)),
            'original_nouns':len(_classes(oldall,noun=True)),
            'expanded_nouns':len(_classes(newall,noun=True)),
            'trimmed_to_sliding_window_mismatch':True,
            'source_train_annotations_sha256':file_digest(root/ANNOTATION_REL),
            'original_v180_plan_sha256':digest_dict(prior),
            'P05_P06_or_P01_labels_loaded':False,
            'notes':['More clips and more unique classes do not guarantee improved recognition',
                     'Only P02/P03/P04 were used; a proper independent final test remains necessary']}


def conservative_lopo_plan(root:Path)->dict:
    proto,reports=training_evidence(root)
    prior=read_json(root/'reports/v180/tsm_head_training_plan.json')
    verify_frozen_plan(root,prior)
    if sorted(item['participant_id'] for item in proto['train'])!=list(FOLDS):
        raise ImprovementError('Unexpected frozen train participants')
    by_video={v['video_id']:v for v in prior['train_video_clips']}
    folds=[]
    for heldout in FOLDS:
        train=[]
        for vid,(_,gt) in sorted(reports.items()):
            if vid.startswith(heldout+'_'):continue
            prior_video=by_video[vid]
            train.append({'video_id':vid,'participant_id':vid[:3],
                          'media_sha256':prior_video['media_sha256'],
                          'media_size_bytes':prior_video['media_size_bytes'],
                          'selected_clips':balanced_clip_selection(gt)})
        test_video=next(vid for vid in reports if vid.startswith(heldout+'_'))
        folds.append({'heldout_participant':heldout,'heldout_video':test_video,
                      'training_participants':sorted([x['participant_id'] for x in train]),
                      'train_videos':train,'heldout_prediction_sha256':next(x['prediction_sha256'] for x in proto['train'] if x['video_id']==test_video)})
    return {'release':RELEASE,'status':'TRAIN_ONLY_CONSERVATIVE_LOPO_PLAN_NO_DEV',
            'protocol_sha256':file_digest(root/PROTOCOL_REL),
            'train_annotation_sha256':file_digest(root/ANNOTATION_REL),
            'original_plan_sha256':digest_dict(prior),
            'checkpoint_sha256':file_digest(root/CHECKPOINT_REL),
            'official_model_source_commit':prior['official_source_commit'],
            'method':'frozen_backbone_label_smoothed_L2_anchored_head',
            'sampling':'train_only_rare_joint_pair_round_robin_max96_per_video',
            'max_clips_per_training_video':MAX_BALANCED_CLIPS,
            'epochs':LOPO_EPOCHS,'lr':LOPO_LR,'weight_decay':LOPO_WEIGHT_DECAY,
            'label_smoothing':LOPO_LABEL_SMOOTHING,'head_anchor_coefficient':LOPO_L2_ANCHOR,
            'seed':LOPO_SEED,'batch_size':1,'grad_clip_norm':1.0,
            'folds':folds,'forbidden_for_fitting':['P01','P05','P06'],
            'one_fold_per_explicit_GPU_command':True,
            'automatic_promotion':False,'independent_test':False,
            'notes':['Preset hyperparameters are a train-only experiment, not selected using P05/P06',
                     'Do NOT run P05/P06 development again to choose a preferred setting',
                     'Pretrained TSM has seen official EPIC train; LOPO tests incremental adaptation only']}


def audit_frozen_lopo(root:Path,plan:dict)->dict:
    expected=conservative_lopo_plan(root)
    if plan!=expected:raise ImprovementError('Conservative LOPO plan was modified')
    pids={f['heldout_participant'] for f in plan['folds']}
    if pids!=set(FOLDS):raise ImprovementError('Unexpected heldout participants')
    for fold in plan['folds']:
        if fold['heldout_participant'] in fold['training_participants'] or len(set(fold['training_participants']))!=2:
            raise ImprovementError('LOPO participant leakage')
    return plan


def write_once(path:Path,document:dict):
    from .model_improvement_v180 import write_once_json
    write_once_json(path,document)


def report_html(failure:dict,coverage:dict,plan:dict)->str:
    import html
    e=lambda s:html.escape(str(s))
    rows=''.join('<tr><td>'+e(x['video_id'])+'</td><td>'+str(x['eligible_midpoint_windows'])+'</td><td>'+str(x['original_correct'])+'</td><td>'+str(x['head_correct'])+'</td><td>'+str(x['corrected'])+'</td><td>'+str(x['introduced'])+'</td></tr>' for x in failure['per_video'])
    sampling=''.join('<tr><td>'+e(x['video_id'])+'</td><td>'+str(x['trimmed_actions_available'])+'</td><td>'+str(x['original_selected'])+'</td><td>'+str(x['expanded_selected'])+'</td><td>'+str(x['original_joint_classes'])+'</td><td>'+str(x['expanded_joint_classes'])+'</td></tr>' for x in coverage['videos'])
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><title>ActionLens v0.19 · Head-only failure and train-only next experiment</title>'
            '<style>body{font:15px/1.55 system-ui;margin:30px auto;max-width:1000px;padding:18px;color:#182c46;background:#f4f6f9}main{background:white;padding:27px;border:1px solid #dbe2e9;border-radius:14px}table{border-collapse:collapse;width:100%}td,th{padding:9px;text-align:left;border-bottom:1px solid #e1e7ee}th{background:#edf3fb}.warn{color:#923b26;font-weight:bold}</style>'
            '<main><h1>ActionLens v0.19 · Evidence-based model recovery</h1><p class="warn">v0.18 head-only fine-tuning FAILED the inspected development comparison. Original TSM retained. No candidate promoted.</p>'
            '<h2>Read-only existing evaluation</h2><p>Equal-participant mean joint-pair change: <strong>'+str(failure['mean_participant_pair_delta'])+'</strong>. Internal temporal mAP change: <strong>'+str(failure['mean_participant_temporal_map_delta'])+'</strong>. Epoch mean training losses: <strong>'+e(failure['mean_training_loss_by_epoch'])+'</strong>. Lower training loss does not imply better video classification.</p>'
            '<table><tr><th>Video</th><th>Eligible</th><th>Baseline correct</th><th>Head correct</th><th>Fixed</th><th>New errors</th></tr>'+rows+'</table>'
            '<h2>Training supervision coverage</h2><p>Original: '+str(coverage['original_total_clips'])+' trimmed clips, '+str(coverage['original_joint_pairs'])+' joint pairs. Proposed train-only sampler: '+str(coverage['expanded_total_clips'])+' clips, '+str(coverage['expanded_joint_pairs'])+' joint pairs.</p>'
            '<table><tr><th>Video</th><th>Eligible trimmed</th><th>Original 32</th><th>Expanded ≤96</th><th>Original pairs</th><th>Expanded pairs</th></tr>'+sampling+'</table>'
            '<h2>Next guarded experiment</h2><p>Fixed train-only leave-one-participant-out folds P02, P03, P04. Conservative one-epoch head-only adaptation, learning rate '+e(plan['lr'])+', label smoothing '+e(plan['label_smoothing'])+', original-head anchoring '+e(plan['head_anchor_coefficient'])+'. No use of P05/P06 for fitting, selection or tuning; no official or independent score claims.</p>'
            '<p>Only after train-only diagnostics should new training coverage or partial-backbone research be considered. Sliding-window temporal recognition and inference runtime must be evaluated separately.</p></main></html>')


def lopo_weight_path(root:Path,plan:dict,participant:str)->Path:
    if participant not in FOLDS:raise ImprovementError('Only train participants P02/P03/P04 permitted for LOPO')
    return root/'weights/actionlens_v190'/f'conservative_head_{participant}_{digest_dict(plan)[:16]}.pt'


def lopo_result_path(root:Path,plan:dict,participant:str)->Path:
    if participant not in FOLDS:raise ImprovementError('Only train participants P02/P03/P04 permitted for LOPO')
    return root/'reports/v190'/f'train_only_lopo_{participant}_{digest_dict(plan)[:16]}.json'


def verify_native_lopo_source(root:Path,plan:dict,participant:str):
    """Validate all protected identities before touching a CUDA model."""
    audit_frozen_lopo(root,plan)
    if participant not in FOLDS:raise ImprovementError('Unapproved holdout participant')
    fold=next(f for f in plan['folds'] if f['heldout_participant']==participant)
    if participant in fold['training_participants'] or any(p in ['P01','P05','P06'] for p in fold['training_participants']):
        raise ImprovementError('LOPO data leakage detected')
    if file_digest(root/CHECKPOINT_REL)!=plan['checkpoint_sha256']:
        raise ImprovementError('Protected original checkpoint changed')
    if lopo_result_path(root,plan,participant).exists() or lopo_weight_path(root,plan,participant).exists():
        raise ImprovementError('LOPO result already exists; never overwrite one-shot evidence')
    return fold


def native_train_and_score_lopo(root:Path,plan:dict,participant:str)->dict:
    """Optional ONE participant's train-only, conservative head adaptation.

    Do not use P05/P06 or P01 images/annotations. No background work, no
    automatic promotion or modification of original baseline video results.
    """
    fold=verify_native_lopo_source(root,plan,participant)
    import os,random,shutil,subprocess,time
    from itertools import zip_longest
    try:import torch
    except ImportError as exc:raise ImprovementError('PyTorch unavailable') from exc
    if not torch.cuda.is_available():raise ImprovementError('NVIDIA CUDA required for opt-in LOPO experiment')
    from .epic_tsm_v080 import safe_checkpoint,load_official_tsm,decode_eight_frames,normalize_rgb_frames,rank_pair_logits,VERBS,NOUNS
    from .model_improvement_v180 import head_linear_modules,freeze_backbone
    from .training_cohort_v160 import local_media,OUT_REL,OFFICIAL_REPO,PINNED_MODEL_COMMIT
    from .video_probe import probe_video
    from .trainable_reranker_v150 import validate_report
    from .epic_actions import read_actions
    from .performance_v110 import _gt_alignment
    from .action_eval import detection_metrics
    from run_epic_tsm_v080 import segments_from_windows
    repo=root/'tools/epic100_official_action_models'
    def git(*args):
        x=subprocess.run(['git','-C',str(repo),*args],capture_output=True,text=True,timeout=20)
        if x.returncode:raise ImprovementError('Official TSM source unavailable')
        return x.stdout.strip()
    if git('rev-parse','HEAD')!=PINNED_MODEL_COMMIT or git('remote','get-url','origin').removesuffix('.git').rstrip('/')!=OFFICIAL_REPO:
        raise ImprovementError('Official TSM source commit/remote mismatch')
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:raise ImprovementError('FFmpeg/FFprobe required')
    # Complete path/hash/probe verification precedes torch model creation.
    infos={}
    for t in fold['train_videos']:
        vid=t['video_id'];file=local_media(root,vid)
        if not file or file.stat().st_size!=t['media_size_bytes'] or file_digest(file)!=t['media_sha256']:
            raise ImprovementError('Training video missing or altered: '+vid)
        meta=probe_video(file,ffprobe)
        if meta.get('probe_status')!='PROBED_UNVERIFIED':raise ImprovementError('Invalid training video probe')
        if any(c['end']>float(meta['duration_seconds'])+.25 for c in t['selected_clips']):
            raise ImprovementError('Training clip outside video duration')
        infos[vid]=(file,meta)
    held=fold['heldout_video'];held_file=local_media(root,held)
    if not held_file:raise ImprovementError('Held-out TRAIN participant media missing')
    held_meta=probe_video(held_file,ffprobe)
    baseline_path=root/OUT_REL/(held+'_tsm_windows.json')
    if file_digest(baseline_path)!=fold['heldout_prediction_sha256']:
        raise ImprovementError('Original heldout TRAIN predictions changed')
    baseline=read_json(baseline_path);base_rows=validate_report(baseline,held)
    if baseline['model'].get('checkpoint_sha256')!=plan['checkpoint_sha256']:
        raise ImprovementError('Base inference checkpoint mismatch')
    if abs(float(held_meta['duration_seconds'])-float(baseline['model']['video_duration']))>.05:
        raise ImprovementError('Heldout video duration differs from stored TSM inference')
    gt=read_actions(root/ANNOTATION_REL,held)
    if not gt:raise ImprovementError('Train-only heldout labels unavailable')
    random.seed(LOPO_SEED);torch.manual_seed(LOPO_SEED);torch.cuda.manual_seed_all(LOPO_SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    timer=time.monotonic()
    model,_=load_official_tsm(repo,safe_checkpoint(root/CHECKPOINT_REL),device='cuda')
    head_name,head=head_linear_modules(model,torch);freeze_backbone(model,head)
    base_head={k:v.detach().clone() for k,v in head.state_dict().items()}
    anchors=[p.detach().clone() for p in head.parameters()]
    optimizer=torch.optim.AdamW(head.parameters(),lr=LOPO_LR,weight_decay=LOPO_WEIGHT_DECAY)
    model.eval()
    train_clips=[]
    lists=[v['selected_clips'] for v in fold['train_videos']]
    for group in zip_longest(*lists):
        for clip in group:
            if clip is not None:train_clips.append(clip)
    if not train_clips:raise ImprovementError('No LOPO training clips')
    train_losses=[]
    for epoch in range(LOPO_EPOCHS):
        loss_sum=0.
        for index,c in enumerate(train_clips,1):
            file,info=infos[c['video_id']]
            frames=decode_eight_frames(file,c['start'],c['end'],width=info['width'],height=info['height'],ffmpeg=ffmpeg)
            x=normalize_rgb_frames(frames,torch).to('cuda')
            verb=torch.tensor([c['verb_class']],dtype=torch.long,device='cuda')
            noun=torch.tensor([c['noun_class']],dtype=torch.long,device='cuda')
            optimizer.zero_grad(set_to_none=True)
            outputs=model(x)
            if not isinstance(outputs,torch.Tensor) or tuple(outputs.shape)!=(1,VERBS+NOUNS) or not torch.isfinite(outputs).all():
                raise ImprovementError('Invalid TSM training logits')
            ce=(torch.nn.functional.cross_entropy(outputs[:,:VERBS],verb,label_smoothing=LOPO_LABEL_SMOOTHING)
                +torch.nn.functional.cross_entropy(outputs[:,VERBS:],noun,label_smoothing=LOPO_LABEL_SMOOTHING))
            anchor=sum(torch.sum((p-ref)**2) for p,ref in zip(head.parameters(),anchors))
            loss=ce+LOPO_L2_ANCHOR*anchor
            if not torch.isfinite(loss):raise ImprovementError('Nonfinite LOPO training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.0);optimizer.step()
            loss_sum+=float(loss.detach().cpu())
            if index==1 or index%20==0 or index==len(train_clips):
                print(f'V190_TRAIN_ONLY_LOPO: {participant} epoch={epoch+1}/{LOPO_EPOCHS} clip={index}/{len(train_clips)}',flush=True)
        train_losses.append(round(loss_sum/len(train_clips),6))
    model.eval();candidate=[]
    for index,row in enumerate(base_rows,1):
        frames=decode_eight_frames(held_file,float(row['window_start']),float(row['window_end']),width=held_meta['width'],height=held_meta['height'],ffmpeg=ffmpeg)
        x=normalize_rgb_frames(frames,torch).to('cuda')
        with torch.inference_mode():top=rank_pair_logits(model(x),torch,top_k=5)
        candidate.append({**row,'verb_class':top[0]['verb_class'],'noun_class':top[0]['noun_class'],
                          'confidence':top[0]['confidence'],'top5':top})
        if index==1 or index%25==0 or index==len(base_rows):
            print(f'V190_TRAIN_ONLY_LOPO_INFER: {participant} {index}/{len(base_rows)}',flush=True)
    n=old=new=corrected=introduced=0
    for a,b in zip(base_rows,candidate):
        truth,_=_gt_alignment(a,gt)
        if truth is None:continue
        n+=1;key=(truth.verb_class,truth.noun_class)
        aok=(a['verb_class'],a['noun_class'])==key
        bok=(b['verb_class'],b['noun_class'])==key
        old+=int(aok);new+=int(bok);corrected+=int(bok and not aok);introduced+=int(aok and not bok)
    if not n or new-old!=corrected-introduced:raise ImprovementError('Train-only heldout accounting failed')
    baseline_map=detection_metrics(gt,baseline['event_predictions'])['mean_map']
    candidate_events=segments_from_windows(candidate,duration=float(held_meta['duration_seconds']),stride=2.)
    candidate_map=detection_metrics(gt,candidate_events)['mean_map']
    target=lopo_weight_path(root,plan,participant)
    receipt=lopo_result_path(root,plan,participant)
    target.parent.mkdir(parents=True,exist_ok=True);receipt.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.pt.tmp')
    try:
        if target.exists() or receipt.exists():raise ImprovementError('Refusing overwrite of existing LOPO evidence')
        torch.save({'head_state':{k:v.detach().cpu() for k,v in head.state_dict().items()},
                    'head_name':head_name,'plan_sha256':digest_dict(plan),
                    'heldout_train_participant':participant,'base_checkpoint_sha256':plan['checkpoint_sha256']},tmp)
        if target.exists():raise ImprovementError('Candidate weights already exist')
        os.replace(tmp,target)
    finally:
        if tmp.exists():tmp.unlink()
    result={'release':RELEASE,'status':'TRAIN_ONLY_LOPO_SINGLE_FOLD_COMPLETE_NO_PROMOTION',
            'plan_sha256':digest_dict(plan),'heldout_train_participant':participant,'heldout_train_video':held,
            'train_participants':fold['training_participants'],'training_clips':len(train_clips),
            'training_losses':train_losses,'original_correct':old,'candidate_correct':new,
            'corrected':corrected,'introduced':introduced,'eligible_midpoint_windows':n,
            'baseline_pair_agreement':round(old/n,6),'candidate_pair_agreement':round(new/n,6),
            'delta_pair_agreement':round((new-old)/n,6),
            'baseline_internal_temporal_map':round(float(baseline_map),6),
            'candidate_internal_temporal_map':round(float(candidate_map),6),
            'delta_internal_temporal_map':round(float(candidate_map)-float(baseline_map),6),
            'candidate_head_sha256':file_digest(target),
            'protected_checkpoint_sha256':file_digest(root/CHECKPOINT_REL),
            'elapsed_seconds':round(time.monotonic()-timer,3),
            'development_labels_read':False,'validation_labels_read':False,
            'independent_test':False,'automatic_promotion':False}
    if result['protected_checkpoint_sha256']!=plan['checkpoint_sha256']:
        raise ImprovementError('Protected pretrained checkpoint changed during train-only LOPO')
    write_once(receipt,result)
    return result


def audit_lopo_receipts(root:Path,plan:dict)->dict:
    audit_frozen_lopo(root,plan)
    completed=[];missing=[]
    for pid in FOLDS:
        path=lopo_result_path(root,plan,pid);weight=lopo_weight_path(root,plan,pid)
        if not path.exists() and not weight.exists():missing.append(pid);continue
        if not (path.is_file() and weight.is_file()):raise ImprovementError('Incomplete LOPO fold artifact: '+pid)
        row=read_json(path)
        if (row.get('status')!='TRAIN_ONLY_LOPO_SINGLE_FOLD_COMPLETE_NO_PROMOTION' or
            row.get('heldout_train_participant')!=pid or
            row.get('plan_sha256')!=digest_dict(plan) or
            row.get('candidate_head_sha256')!=file_digest(weight) or
            row.get('protected_checkpoint_sha256')!=plan['checkpoint_sha256'] or
            row.get('automatic_promotion') is not False or
            row.get('development_labels_read') is not False or
            row.get('validation_labels_read') is not False):
            raise ImprovementError('LOPO fold receipt invalid: '+pid)
        matching_fold=next(f for f in plan['folds'] if f['heldout_participant']==pid)
        if (row.get('heldout_train_video')!=matching_fold['heldout_video'] or
            row.get('train_participants')!=matching_fold['training_participants']):
            raise ImprovementError('LOPO fold source participant identity mismatch: '+pid)
        n=int(row['eligible_midpoint_windows'])
        cb=int(row['original_correct']);cc=int(row['candidate_correct'])
        fixed=int(row['corrected']);introduced=int(row['introduced'])
        if (n<=0 or not (0<=cb<=n and 0<=cc<=n and 0<=fixed<=n and 0<=introduced<=n) or
            cc-cb!=fixed-introduced or
            abs(_finite(row.get('delta_pair_agreement'),'LOPO delta')-(cc-cb)/n)>2e-6 or
            abs(_finite(row.get('delta_internal_temporal_map'),'LOPO mAP delta')-
                (_finite(row.get('candidate_internal_temporal_map'),'candidate temporal mAP')-
                 _finite(row.get('baseline_internal_temporal_map'),'baseline temporal mAP')))>2e-6):
            raise ImprovementError('Inconsistent LOPO correction/metric counts: '+pid)
        completed.append({'participant_id':pid,'video_id':row['heldout_train_video'],
                          'delta_pair_agreement':row['delta_pair_agreement'],
                          'delta_internal_temporal_map':row['delta_internal_temporal_map'],
                          'corrected':row['corrected'],'introduced':row['introduced'],
                          'eligible_midpoint_windows':n})
    result={'release':RELEASE,'status':'TRAIN_ONLY_LOPO_INCOMPLETE' if missing else 'TRAIN_ONLY_LOPO_ALL_FOLDS_COMPLETE_NOT_HELDOUT',
            'completed':completed,'missing':missing,'automatic_promotion':False,'P05_P06_evaluated':False,
            'independent_test':False}
    if not missing:
        result['mean_participant_delta_pair_agreement']=round(sum(v['delta_pair_agreement'] for v in completed)/len(completed),6)
        result['mean_participant_delta_internal_temporal_map']=round(sum(v['delta_internal_temporal_map'] for v in completed)/len(completed),6)
    return result
