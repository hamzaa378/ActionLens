"""ActionLens v0.18: supervised-recognition diagnosis and guarded head-only experiments.

All analyzed labels MUST originate from locked EPIC_100_train participant videos.
P05/P06 and P01 are never loaded for fitting or model selection. The pretrained
TSM weights are never overwritten. This module has no import-time torch cost.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .training_cohort_v160 import (ANNOTATION_REL, CHECKPOINT_REL, OUT_REL, PROTOCOL_REL,
                                    PINNED_MODEL_COMMIT, read_json, file_digest, local_media)
from .trainable_reranker_v150 import (TrainingProtocolError, validate_protocol, validate_report)
from .epic_actions import Action, read_actions
from .performance_v110 import _gt_alignment

TRAIN_PREFIX = ('P02','P03','P04')  # validated against immutable v0.15 protocol, not an alternate cohort
EXPECTED_EPOCHS = 2
MAX_CLIPS_PER_VIDEO = 32
LR = 1e-4
WEIGHT_DECAY = 1e-4
SEED = 180
MAX_CLIP_SECONDS = 12.0

class ImprovementError(TrainingProtocolError):
    pass


def digest_dict(data:dict)->str:
    return hashlib.sha256((json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n').encode('utf-8')).hexdigest()


def frozen_protocol(root:Path)->dict:
    path=root/PROTOCOL_REL
    if not path.is_file(): raise ImprovementError('Locked v0.15 manifest missing; run v0.16 protocol freeze')
    doc=read_json(path)
    validate_protocol(doc)
    trains=doc['train']; dev=doc['development']
    if len(trains)!=3 or len(dev)!=2:
        raise ImprovementError('Require three locked training and two development videos')
    if sorted(x['participant_id'] for x in trains)!=list(TRAIN_PREFIX):
        raise ImprovementError('Expected locked P02/P03/P04 training participants; never reselect silently')
    if any(x['participant_id'] in set(TRAIN_PREFIX) or x['participant_id']=='P01' for x in dev):
        raise ImprovementError('Training/development participant overlap or P01 use forbidden')
    if doc.get('annotations')!='EPIC_100_train.csv' or doc.get('automatic_promotion') is not False:
        raise ImprovementError('Untrusted split or promotion policy')
    ckpt=root/CHECKPOINT_REL
    if not ckpt.is_file() or file_digest(ckpt)!=doc['checkpoint_sha256']:
        raise ImprovementError('Protected pretrained checkpoint missing or hash mismatch')
    return doc


def training_evidence(root:Path)->tuple[dict,dict[str,tuple[dict,list[Action]]]]:
    proto=frozen_protocol(root)
    from .training_cohort_v160 import PINNED_MODEL_COMMIT, EXPECTED_PREPROCESS
    annotation=root/ANNOTATION_REL
    if not annotation.is_file():raise ImprovementError('EPIC_100_train.csv missing')
    reports={}
    for item in proto['train']:
        vid=item['video_id']
        path=root/OUT_REL/(vid+'_tsm_windows.json')
        if not path.is_file() or file_digest(path)!=item['prediction_sha256']:
            raise ImprovementError('Missing or modified original training prediction: '+vid)
        obj=read_json(path)
        validate_report(obj,vid)
        meta=obj.get('model') or {}
        if (meta.get('checkpoint_sha256')!=proto['checkpoint_sha256'] or
            (meta.get('source') or {}).get('commit')!=PINNED_MODEL_COMMIT or
            meta.get('preprocessing')!=EXPECTED_PREPROCESS or
            meta.get('full_video_processed') is not True):
            raise ImprovementError('Original TSM source or preprocessing mismatch: '+vid)
        gt=read_actions(annotation,vid)
        if not gt:raise ImprovementError('No official TRAIN annotations for '+vid)
        for action in gt:
            if not (0<=action.verb_class<97 and 0<=action.noun_class<300):
                raise ImprovementError('Out of range official class identifier')
        reports[vid]=(obj,gt)
    return proto,reports


def window_diagnosis(reports:dict[str,tuple[dict,list[Action]]])->dict:
    """TRAIN-only class and confidence error atlas; no GT from dev/validation."""
    by_video=[];confusions=Counter(); noun_only=Counter();verb_only=Counter()
    labels=Counter();predictions=Counter();missed=Counter();score_bins=defaultdict(lambda:[0,0]);duration_bins=defaultdict(lambda:[0,0]);
    for vid,(report,gt) in sorted(reports.items()):
        if vid.startswith('P01') or not vid.startswith(tuple(x+'_' for x in TRAIN_PREFIX)):
            raise ImprovementError('Refusing unapproved training-video diagnostic: '+vid)
        eligible=both=wrong_noun=wrong_verb=wrong_both=outside=0
        for row in validate_report(report,vid):
            true,reason=_gt_alignment(row,gt)
            if true is None:continue
            pair=(true.verb_class,true.noun_class)
            chosen=(row['verb_class'],row['noun_class'])
            eligible+=1;labels[pair]+=1;predictions[chosen]+=1
            key=f'{chosen[0]}:{chosen[1]} -> {pair[0]}:{pair[1]}'
            if chosen==pair:both+=1
            elif chosen[0]==pair[0]:wrong_noun+=1;noun_only[(true.noun_class,row['noun_class'])]+=1
            elif chosen[1]==pair[1]:wrong_verb+=1;verb_only[(true.verb_class,row['verb_class'])]+=1
            else:wrong_both+=1
            if chosen!=pair:confusions[key]+=1
            if pair not in {(t['verb_class'],t['noun_class']) for t in row['top5']}:
                outside+=1;missed[pair]+=1
            score=float(row['confidence']); bin_id=min(9,int(score*10));score_bins[bin_id][0]+=1;score_bins[bin_id][1]+=int(chosen==pair)
            dur=true.end-true.start
            dur_name=('short_lt_2s' if dur<2 else 'medium_2_to_8s' if dur<=8 else 'long_gt_8s')
            duration_bins[dur_name][0]+=1;duration_bins[dur_name][1]+=int(chosen==pair)
        by_video.append({'video_id':vid,'participant_id':vid[:3], 'eligible':eligible,
                         'correct_pair':both,'wrong_noun_only':wrong_noun,'wrong_verb_only':wrong_verb,
                         'both_wrong':wrong_both,'outside_top5':outside,
                         'pair_agreement':round(both/eligible,6) if eligible else None})
    total=sum(row['eligible'] for row in by_video)
    if not total:raise ImprovementError('No eligible train-only windows')
    out={'release':'0.18.0','status':'TRAIN_ONLY_RECOGNITION_ERROR_ATLAS_NOT_HELDOUT',
         'training_videos':by_video,'train_eligible_windows':total,
         'train_correct_windows':sum(row['correct_pair'] for row in by_video),
         'train_wrong_noun_only':sum(row['wrong_noun_only'] for row in by_video),
         'train_wrong_verb_only':sum(row['wrong_verb_only'] for row in by_video),
         'train_both_wrong':sum(row['both_wrong'] for row in by_video),
         'train_outside_top5':sum(row['outside_top5'] for row in by_video),
         'top_train_pair_confusions':[{'pair_confusion':k,'windows':n} for k,n in confusions.most_common(25)],
         'top_train_noun_confusions':[{'ground_truth_noun_id':a,'predicted_noun_id':b,'windows':n} for (a,b),n in noun_only.most_common(15)],
         'top_train_verb_confusions':[{'ground_truth_verb_id':a,'predicted_verb_id':b,'windows':n} for (a,b),n in verb_only.most_common(15)],
         'top_gt_outside_top5':[{'verb_class':a,'noun_class':b,'windows':n} for (a,b),n in missed.most_common(20)],
         'confidence_bins':[{'bin':i,'eligible':x[0],'pair_correct':x[1], 'pair_agreement':round(x[1]/x[0],6) if x[0] else None} for i,x in sorted(score_bins.items())],
         'action_duration_strata':[{'duration_group':i,'eligible':x[0],'pair_correct':x[1], 'pair_agreement':round(x[1]/x[0],6) if x[0] else None} for i,x in sorted(duration_bins.items())],
         'gt_action_class_count':len(labels),'predicted_action_class_count':len(predictions),
         'class_coverage_note':'Counts are from midpoint-overlapping labeled TSM windows, not all annotated EPIC segments',
         'development_annotations_accessed':False,'validation_annotations_accessed':False,
         'pretrained_tsm_modified':False,'candidate_selected':None,'confidence_interval':None}
    if (out['train_correct_windows']+out['train_wrong_noun_only']+out['train_wrong_verb_only']+out['train_both_wrong']!=total or
        sum(v['eligible'] for v in out['confidence_bins'])!=total):
        raise ImprovementError('Train-only diagnosis accounting error')
    return out


def select_clips(actions:list[Action], max_clips:int=MAX_CLIPS_PER_VIDEO)->list[dict]:
    """Deterministic label-blind temporal sampling of trimmed annotations.

    Does not over-sample high-confidence, better-performing, or rare ground-truth
    classes; future sampling ablations must be frozen before development review.
    """
    if not isinstance(max_clips,int) or not 1<=max_clips<=64:
        raise ImprovementError('Allowed clips per video: 1..64')
    usable=[a for a in actions if a.end>a.start and a.start>=0 and a.end-a.start<=MAX_CLIP_SECONDS
            and 0<=a.verb_class<97 and 0<=a.noun_class<300]
    usable=sorted(usable,key=lambda x:(x.start,x.end,x.narration_id))
    if not usable:raise ImprovementError('No eligible trimmed annotation clips')
    if len(usable)<=max_clips:chosen=usable
    else:
        # Rational-index quantiles include both ends, deterministic across machines.
        chosen=[usable[i*(len(usable)-1)//(max_clips-1)] for i in range(max_clips)] if max_clips>1 else [usable[len(usable)//2]]
    return [{'video_id':a.video_id,'narration_id':a.narration_id,'start':a.start,'end':a.end,
             'verb_class':a.verb_class,'noun_class':a.noun_class} for a in chosen]


def training_plan(root:Path,proto:dict,reports:dict[str,tuple[dict,list[Action]]],max_clips:int=MAX_CLIPS_PER_VIDEO)->dict:
    clips=[]
    for vid,(_,gt) in sorted(reports.items()):
        media=local_media(root,vid)
        if media is None:raise ImprovementError('Missing original training video: '+vid)
        selected=select_clips(gt,max_clips)
        clips.append({'video_id':vid,'participant_id':vid[:3],'media_size_bytes':media.stat().st_size,
                      'media_sha256':file_digest(media),'selected_clips':selected,'selected_count':len(selected)})
    return {'release':'0.18.0','status':'TRAIN_ONLY_TSM_HEAD_FINETUNE_PLAN_FROZEN',
            'description':'Train only the unique final Linear(397) head; strictly load original TSM model; never modify source checkpoint',
            'protocol_sha256':file_digest(root/PROTOCOL_REL),
            'base_checkpoint_sha256':proto['checkpoint_sha256'],
            'official_source_commit':PINNED_MODEL_COMMIT,
            'train_annotation_sha256':file_digest(root/ANNOTATION_REL),
            'train_predictions_sha256':{r['video_id']:r['prediction_sha256'] for r in proto['train']},
            'train_video_clips':clips,'epochs':EXPECTED_EPOCHS,'lr':LR,'weight_decay':WEIGHT_DECAY,'seed':SEED,
            'max_clips_per_video':max_clips,'batch_size':1,'grad_clip_norm':1.,
            'development_video_ids':[r['video_id'] for r in proto['development']],
            'development_labels_allowed_for_fitting':False,'validation_labels_allowed_for_fitting':False,
            'automatic_model_promotion':False,'preserve_original_checkpoint':True,
            'native_gpu_execution_verified':False,
            'notes':['Training clips are trimmed official EPIC annotations; old inference uses sliding four-second windows',
                     'EPIC baseline pretrained using EPIC train split, so participant separation does not make TSM independently held out',
                     'Only a few videos available. Overfitting risk is high. One-shot development comparison only.']}


def verify_frozen_plan(root:Path,plan:dict)->dict:
    proto,reports=training_evidence(root)
    if plan.get('status')!='TRAIN_ONLY_TSM_HEAD_FINETUNE_PLAN_FROZEN':raise ImprovementError('Unexpected fine-tune plan status')
    actual=training_plan(root,proto,reports,plan.get('max_clips_per_video'))
    if plan != actual:raise ImprovementError('Frozen head-only plan differs from current media/annotations/parameters')
    return actual


def head_linear_modules(model,torch):
    """Find EXACTLY one trainable final 397-way Linear module, else fail closed."""
    choices=[(name,layer) for name,layer in model.named_modules()
             if isinstance(layer,torch.nn.Linear) and layer.out_features==397]
    if len(choices)!=1:raise ImprovementError('Expected exactly one 397-output Linear head in strictly loaded TSM, found '+str(len(choices)))
    return choices[0]


def freeze_backbone(model,head):
    for param in model.parameters():param.requires_grad_(False)
    for param in head.parameters():param.requires_grad_(True)
    if set(map(id,filter(lambda p:p.requires_grad,model.parameters())))!=set(map(id,head.parameters())):
        raise ImprovementError('Incorrect trainable parameter set')
    return sum(p.numel() for p in head.parameters())


def candidate_path(root:Path,plan:dict)->Path:
    return root/'weights/actionlens_v180'/('tsm_head_'+digest_dict(plan)[:16]+'.pt')


def evidence_path(root:Path,plan:dict)->Path:
    return root/'reports/v180'/('head_fit_'+digest_dict(plan)[:16]+'.json')


def write_once_json(path:Path,data:dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    serialized=json.dumps(data,indent=2,ensure_ascii=False,sort_keys=True)+'\n'
    if path.exists():
        if path.read_text(encoding='utf8')!=serialized:raise ImprovementError('Existing report differs; refusing overwrite: '+str(path))
        return
    with path.open('x',encoding='utf8') as out:out.write(serialized)


def native_head_train(root:Path,plan:dict,*,device:str='cuda')->dict:
    """Explicit one-shot head-only TRAIN on official-train trimmed clips.

    Optional native GPU path: software tests cover gates and accounting, but the
    specific official TSM runtime must pass user-side CUDA execution.
    """
    if device!='cuda':raise ImprovementError('Real head-only training requires explicit local CUDA device')
    verify_frozen_plan(root,plan)
    target=candidate_path(root,plan);receipt=evidence_path(root,plan)
    if target.exists() or receipt.exists():raise ImprovementError('Candidate already exists; never overwrite fitted evidence')
    import os, random, shutil, time
    try:import torch
    except ImportError as exc:raise ImprovementError('PyTorch unavailable in installed .venv') from exc
    if not torch.cuda.is_available():raise ImprovementError('CUDA unavailable: head-only experiment not started')
    from .epic_tsm_v080 import safe_checkpoint,load_official_tsm,decode_eight_frames,normalize_rgb_frames,VERBS,NOUNS
    from .video_probe import probe_video
    from .training_cohort_v160 import OFFICIAL_REPO
    from itertools import zip_longest
    from sys import path as syspath
    sys_repo=root/'tools/epic100_official_action_models'
    from subprocess import run
    import subprocess
    def _git(*args):
        cmd=run(['git','-C',str(sys_repo),*args],capture_output=True,text=True,timeout=20)
        if cmd.returncode:raise ImprovementError('Official source Git identity check failed')
        return cmd.stdout.strip()
    if _git('rev-parse','HEAD')!=PINNED_MODEL_COMMIT:
        raise ImprovementError('Official TSM source is not pinned revision')
    origin=_git('remote','get-url','origin').removesuffix('.git').rstrip('/')
    if origin!=OFFICIAL_REPO:raise ImprovementError('Official TSM Git origin mismatch')
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:raise ImprovementError('FFmpeg and FFprobe required')
    random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    state=safe_checkpoint(root/CHECKPOINT_REL)
    model,prefix=load_official_tsm(sys_repo,state,device=device)
    head_name,head=head_linear_modules(model,torch)
    trainable_count=freeze_backbone(model,head)
    if trainable_count>5_000_000 or trainable_count<=0:raise ImprovementError('Unexpected parameter count in classifier head')
    model.eval() # Preserves frozen pretrained BatchNorm statistics.
    optim=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    clips=[];video_info={}
    for video in plan['train_video_clips']:
        vid=video['video_id'];file=local_media(root,vid)
        if not file or file_digest(file)!=video['media_sha256']:
            raise ImprovementError('Source media missing or modified during training: '+vid)
        probed=probe_video(file,ffprobe)
        if probed.get('probe_status')!='PROBED_UNVERIFIED':raise ImprovementError('FFprobe rejected training video '+vid)
        if any(float(c['end'])>float(probed['duration_seconds'])+.25 for c in video['selected_clips']):
            raise ImprovementError('Training annotations extend beyond video: '+vid)
        video_info[vid]=(file,probed)
    # Round-robin training samples guarantee each participant is represented regularly.
    lists=[v['selected_clips'] for v in plan['train_video_clips']]
    for group in zip_longest(*lists):
        for item in group:
            if item is not None:clips.append(item)
    if not clips:raise ImprovementError('No training clips')
    history=[];timer=time.monotonic()
    for epoch in range(EXPECTED_EPOCHS):
        total_loss=0.;predicted_correct=0
        for ci,c in enumerate(clips,1):
            file,meta=video_info[c['video_id']]
            frames=decode_eight_frames(file,c['start'],c['end'],width=meta['width'],height=meta['height'],ffmpeg=ffmpeg)
            x=normalize_rgb_frames(frames,torch).to(device)
            verb=torch.tensor([c['verb_class']],dtype=torch.long,device=device)
            noun=torch.tensor([c['noun_class']],dtype=torch.long,device=device)
            optim.zero_grad(set_to_none=True)
            outputs=model(x)
            if not isinstance(outputs,torch.Tensor) or tuple(outputs.shape)!=(1,VERBS+NOUNS):
                raise ImprovementError('Strictly loaded TSM did not return [1,397] logits')
            if not torch.isfinite(outputs).all():raise ImprovementError('Nonfinite network output')
            loss=torch.nn.functional.cross_entropy(outputs[:,:VERBS],verb)+torch.nn.functional.cross_entropy(outputs[:,VERBS:],noun)
            if not torch.isfinite(loss):raise ImprovementError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),max_norm=1.)
            optim.step()
            total_loss+=float(loss.detach().cpu())
            predicted_correct+=int(int(outputs[:,:VERBS].argmax(1))==c['verb_class'] and int(outputs[:,VERBS:].argmax(1))==c['noun_class'])
            print(f'V180_TRAIN: epoch={epoch+1}/{EXPECTED_EPOCHS} clip={ci}/{len(clips)} loss={float(loss.detach().cpu()):.5f}',flush=True)
        history.append({'epoch':epoch+1,'train_clip_count':len(clips),'mean_train_verb_plus_noun_cross_entropy':round(total_loss/len(clips),6),
                        'training_clip_joint_accuracy':round(predicted_correct/len(clips),6)})
    if file_digest(root/CHECKPOINT_REL)!=plan['base_checkpoint_sha256']:
        raise ImprovementError('Original pretrained checkpoint hash changed during training')
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.pt.tmp')
    try:
        torch.save({'head_state':{k:v.detach().cpu() for k,v in head.state_dict().items()},
                    'head_name':head_name,'plan_sha256':digest_dict(plan),'base_checkpoint_sha256':plan['base_checkpoint_sha256']},tmp)
        if target.exists():raise ImprovementError('Refusing overwrite of trained candidate weights')
        os.replace(tmp,target)
    finally:
        if tmp.exists():tmp.unlink()
    result={'release':'0.18.0','status':'NATIVE_HEAD_ONLY_FITTED_NOT_PROMOTED',
            'source_protocol_sha256':plan['protocol_sha256'],'plan_sha256':digest_dict(plan),
            'base_checkpoint_sha256':plan['base_checkpoint_sha256'],
            'candidate_head_sha256':file_digest(target),
            'candidate_weight_path':str(target.relative_to(root)).replace('\\','/'),
            'head_module':head_name,'trainable_parameter_count':trainable_count,
            'frozen_backbone':True,'epochs':EXPECTED_EPOCHS,'clips_per_epoch':len(clips),
            'train_history':history,'device':device,'elapsed_seconds':round(time.monotonic()-timer,3),
            'development_labels_used_for_training':False,'validation_labels_used_for_training':False,
            'production_model_modified':False,'automatic_promotion':False,
            'native_gpu_execution_verified':True,
            'note':'Small local cohort; training clip accuracy does not prove generalization or temporal mAP improvement'}
    write_once_json(receipt,result)
    return result


def native_head_development(root:Path,plan:dict)->dict:
    """One-shot comparison against ORIGINAL TSM on locked train-split dev videos.

    Requires explicit DEV permission. No model fitting, optimizer, or selection.
    """
    verify_frozen_plan(root,plan)
    target=candidate_path(root,plan);receipt=evidence_path(root,plan)
    if not target.is_file() or not receipt.is_file():raise ImprovementError('Head-only TRAIN candidate and receipt required')
    record=read_json(receipt)
    if (record.get('status')!='NATIVE_HEAD_ONLY_FITTED_NOT_PROMOTED' or
        record.get('plan_sha256')!=digest_dict(plan) or
        record.get('candidate_head_sha256')!=file_digest(target) or
        record.get('automatic_promotion') is not False):
        raise ImprovementError('Candidate provenance cannot be verified')
    report_path=root/'reports/v180'/('head_dev_'+digest_dict(plan)[:16]+'.json')
    if report_path.exists():raise ImprovementError('Development report already exists; one-shot evaluation prevents repeated tuning')
    try:import torch
    except ImportError as exc:raise ImprovementError('PyTorch missing') from exc
    if not torch.cuda.is_available():raise ImprovementError('CUDA required for native development inference')
    import shutil,subprocess
    from .epic_tsm_v080 import (safe_checkpoint,load_official_tsm,decode_eight_frames,
                                normalize_rgb_frames,rank_pair_logits)
    from .video_probe import probe_video
    from .training_cohort_v160 import OFFICIAL_REPO
    from .action_eval import detection_metrics
    from .trainable_reranker_v150 import validate_report
    from .epic_actions import read_actions
    from .performance_v110 import _gt_alignment
    from .epic_tsm_v080 import TSMCompatibilityError
    repo=root/'tools/epic100_official_action_models'
    rev=subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True,text=True,timeout=20)
    remote=subprocess.run(['git','-C',str(repo),'remote','get-url','origin'],capture_output=True,text=True,timeout=20)
    if (rev.returncode or rev.stdout.strip()!=PINNED_MODEL_COMMIT or remote.returncode or
        remote.stdout.strip().removesuffix('.git').rstrip('/')!=OFFICIAL_REPO):
        raise ImprovementError('Official TSM source is not pinned')
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:raise ImprovementError('FFmpeg/FFprobe required')
    model,_=load_official_tsm(repo,safe_checkpoint(root/CHECKPOINT_REL),device='cuda')
    head_name,head=head_linear_modules(model,torch)
    saved=torch.load(str(target),map_location='cpu',weights_only=True)
    if (not isinstance(saved,dict) or saved.get('head_name')!=head_name or
        saved.get('plan_sha256')!=digest_dict(plan) or
        saved.get('base_checkpoint_sha256')!=plan['base_checkpoint_sha256']):
        raise ImprovementError('Candidate serialized weights provenance invalid')
    head.load_state_dict(saved['head_state'],strict=True)
    model.eval()
    from .trainable_reranker_v150 import TrainingProtocolError
    from .action_eval import validate_predictions
    output_rows=[]
    # Import same stride-derived segment builder as baseline through scripts path,
    # which is explicitly wired by CLI; do not write to the original outputs dir.
    from run_epic_tsm_v080 import segments_from_windows
    for item in read_json(root/PROTOCOL_REL)['development']:
        vid=item['video_id'];pid=item['participant_id']
        if pid in TRAIN_PREFIX or pid=='P01':raise ImprovementError('Forbidden development participant')
        original_path=root/OUT_REL/(vid+'_tsm_windows.json')
        if file_digest(original_path)!=item['prediction_sha256']:
            raise ImprovementError('Original development prediction report modified')
        baseline=read_json(original_path)
        orig_rows=validate_report(baseline,vid)
        if baseline['model'].get('checkpoint_sha256')!=plan['base_checkpoint_sha256']:
            raise ImprovementError('Development baseline checkpoint mismatch')
        video=local_media(root,vid)
        if video is None:raise ImprovementError('Development media unavailable: '+vid)
        meta=probe_video(video,ffprobe)
        if meta.get('probe_status')!='PROBED_UNVERIFIED' or abs(float(meta['duration_seconds'])-float(baseline['model']['video_duration']))>.05:
            raise ImprovementError('Development video does not match original report')
        candidate=[]
        for i,row in enumerate(orig_rows):
            frames=decode_eight_frames(video,float(row['window_start']),float(row['window_end']),width=meta['width'],height=meta['height'],ffmpeg=ffmpeg)
            x=normalize_rgb_frames(frames,torch).to('cuda')
            with torch.inference_mode():top=rank_pair_logits(model(x),torch,top_k=5)
            candidate.append({**row,'verb_class':top[0]['verb_class'],'noun_class':top[0]['noun_class'],
                              'confidence':top[0]['confidence'],'top5':top})
            print(f'V180_DEV: {vid} {i+1}/{len(orig_rows)}',flush=True)
        gt=read_actions(root/ANNOTATION_REL,vid)
        if not gt:raise ImprovementError('No official train-split dev annotations for '+vid)
        n=correct_base=correct_new=corrected=introduced=0
        for a,b in zip(orig_rows,candidate):
            label,_=_gt_alignment(a,gt)
            if label is None:continue
            n+=1;truth=(label.verb_class,label.noun_class)
            prev=(a['verb_class'],a['noun_class'])==truth
            new=(b['verb_class'],b['noun_class'])==truth
            correct_base+=int(prev);correct_new+=int(new)
            corrected+=int(new and not prev);introduced+=int(prev and not new)
        if n==0:raise ImprovementError('No eligible midpoint windows in '+vid)
        cand_events=segments_from_windows(candidate,duration=float(meta['duration_seconds']),stride=2.)
        base_score=detection_metrics(gt,baseline['event_predictions'])['mean_map']
        cand_score=detection_metrics(gt,cand_events)['mean_map']
        output_rows.append({'video_id':vid,'participant_id':pid,'eligible_midpoint_windows':n,
                            'baseline_correct':correct_base,'candidate_correct':correct_new,
                            'corrected_errors':corrected,'introduced_errors':introduced,
                            'baseline_pair_agreement':round(correct_base/n,6),
                            'candidate_pair_agreement':round(correct_new/n,6),
                            'baseline_internal_temporal_map':round(base_score,6),
                            'candidate_internal_temporal_map':round(cand_score,6),
                            'delta_pair_agreement':round((correct_new-correct_base)/n,6),
                            'delta_internal_temporal_map':round(cand_score-base_score,6)})
    result={'release':'0.18.0','status':'HEAD_ONLY_DEVELOPMENT_ONE_SHOT_NOT_INDEPENDENT_NOT_PROMOTED',
            'plan_sha256':digest_dict(plan),'candidate_head_sha256':file_digest(target),
            'base_checkpoint_sha256':plan['base_checkpoint_sha256'],
            'per_video':output_rows,'net_corrections':sum(x['corrected_errors']-x['introduced_errors'] for x in output_rows),
            'mean_participant_delta_pair_agreement':round(sum(x['delta_pair_agreement'] for x in output_rows)/len(output_rows),6),
            'mean_participant_delta_internal_temporal_map':round(sum(x['delta_internal_temporal_map'] for x in output_rows)/len(output_rows),6),
            'not_independent_because_base_model_saw_EPIC_train':True,
            'development_used_for_fitting':False,'validation_used_for_fitting':False,
            'automatic_promotion':False,'production_model_modified':False,'confidence_interval':None}
    write_once_json(report_path,result)
    if file_digest(root/CHECKPOINT_REL)!=plan['base_checkpoint_sha256']:
        raise ImprovementError('Original TSM checkpoint modified during evaluation')
    return result
