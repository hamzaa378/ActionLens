"""Frozen no-update temporal context experiment; only inspected TRAIN participants.
No fitting or promotion. Compare context changes with fixed evaluation anchors.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter, defaultdict
import math
from .model_improvement_v180 import ImprovementError, training_evidence, digest_dict
from .head_failure_v190 import PLAN_REL as PREVIOUS_PLAN, audit_lopo_receipts, FOLDS, write_once
from .training_cohort_v160 import (file_digest, read_json, local_media, CHECKPOINT_REL,
    ANNOTATION_REL, PROTOCOL_REL, OUT_REL, PINNED_MODEL_COMMIT, training_catalog)
from .performance_v110 import _gt_alignment, _validated_topk
from .action_eval import detection_metrics

RELEASE='0.20.0'
PLAN=Path('reports/v200/temporal_context_plan.json')
STRATEGIES=('replay','short_2s','short_1s','fusion_4s_2s_1s')
TOL=1e-4


def pair(row):return (row['verb_class'],row['noun_class'])

def centered_clip(start,end,length):
    if not all(math.isfinite(x) for x in (start,end,length)) or not 0<=start<end or length<=0:
        raise ImprovementError('Invalid context interval')
    center=(start+end)/2
    half=min(length,end-start)/2
    return center-half,center+half


def parity(base,replay):
    if len(base)!=len(replay) or not base:raise ImprovementError('Replay coverage mismatch')
    _validated_topk(base);_validated_topk(replay)
    changes=0;set_changes=0;max_error=0.
    for a,b in zip(base,replay):
        if any(a[k]!=b[k] for k in ('video_id','window_index','window_start','window_end')):
            raise ImprovementError('Replay anchor mismatch')
        changes+=int(pair(a)!=pair(b))
        da={pair(t):t['confidence'] for t in a['top5']};db={pair(t):t['confidence'] for t in b['top5']}
        set_changes+=int(da.keys()!=db.keys())
        max_error=max(max_error,abs(a['confidence']-b['confidence']),*(abs(da[k]-db[k]) for k in da.keys()&db.keys()))
    return {'windows':len(base),'top1_changes':changes,'top5_set_changes':set_changes,
            'max_probability_difference':round(max_error,9),'tolerance':TOL,
            'passed':changes==0 and set_changes==0 and max_error<=TOL}


def with_top(row,top):
    return {**{k:row[k] for k in ('video_id','window_index','window_start','window_end')},
            **top[0],'top5':top}


def metrics(base,candidate,gt,duration,baseline_events):
    from run_epic_tsm_v080 import segments_from_windows
    p=parity(base,candidate) # validates anchors and probabilities, not required to pass
    n=old=new=corrected=introduced=verb=noun=top5=0
    skipped=Counter();strata=defaultdict(lambda: [0,0,0]);classes={k:defaultdict(lambda:[0,0,0]) for k in ('verb','noun','pair')}
    for a,b in zip(base,candidate):
        truth,reason=_gt_alignment(a,gt)
        if truth is None:skipped[reason]+=1;continue
        key=(truth.verb_class,truth.noun_class);x=pair(a);y=pair(b);ao=x==key;bo=y==key
        n+=1;old+=ao;new+=bo;corrected+=bo and not ao;introduced+=ao and not bo
        verb+=y[0]==key[0];noun+=y[1]==key[1];top5+=key in {pair(t) for t in b['top5']}
        length=truth.end-truth.start
        tag='lt_2s' if length<2 else '2_to_4s' if length<=4 else 'gt_4s'
        v=strata[tag];v[0]+=1;v[1]+=ao;v[2]+=bo
        for kind,k,ac,bc in [('verb',str(key[0]),x[0]==key[0],y[0]==key[0]),('noun',str(key[1]),x[1]==key[1],y[1]==key[1]),('pair',f'{key[0]}:{key[1]}',ao,bo)]:
            v=classes[kind][k];v[0]+=1;v[1]+=ac;v[2]+=bc
    if not n or new-old!=corrected-introduced:raise ImprovementError('Invalid recognition accounting')
    base_map=detection_metrics(gt,baseline_events)['mean_map']
    candidate_map=detection_metrics(gt,segments_from_windows(candidate,duration=duration,stride=2.))['mean_map']
    return {'eligible':n,'skipped':dict(skipped),'baseline_correct':old,'candidate_correct':new,'corrected':corrected,'introduced':introduced,
            'delta_pair':round((new-old)/n,6),'verb_agreement':round(verb/n,6),'noun_agreement':round(noun/n,6),'top5_pair_agreement':round(top5/n,6),
            'baseline_map':round(base_map,6),'candidate_map':round(candidate_map,6),'delta_map':round(candidate_map-base_map,6),
            'duration_strata':{k:{'support':v[0],'baseline_correct':v[1],'candidate_correct':v[2]} for k,v in sorted(strata.items())},
            'per_class':{k:{c:{'support':v[0],'baseline_correct':v[1],'candidate_correct':v[2]} for c,v in sorted(g.items())} for k,g in classes.items()}}


def make_plan(root):
    previous=read_json(root/PREVIOUS_PLAN)
    audit=audit_lopo_receipts(root,previous)
    if audit['missing']:raise ImprovementError('Complete v0.19 LOPO first')
    proto,evidence=training_evidence(root)
    original=read_json(root/'reports/v180/tsm_head_training_plan.json')
    entries=[]
    for t in original['train_video_clips']:
        vid=t['video_id']; media=local_media(root,vid)
        if vid not in evidence or not media or file_digest(media)!=t['media_sha256']:raise ImprovementError('Original video changed')
        entries.append({'participant_id':vid[:3],'video_id':vid,'media_sha256':t['media_sha256'],
                        'prediction_sha256':file_digest(root/OUT_REL/(vid+'_tsm_windows.json'))})
    if sorted(x['participant_id'] for x in entries)!=list(FOLDS):raise ImprovementError('TRAIN participant mismatch')
    # Metadata-only expansion proposal. Never automatically download/lock/use new videos.
    catalog=training_catalog(root);forbidden={x['participant_id'] for x in proto['train']+proto['development']}|{'P01'}
    pool=[p for p in catalog['participants'] if p not in forbidden]
    expansion=[]
    for i,p in enumerate(pool[:6]):
        vids=sorted(v for v,q in catalog['videos'].items() if q==p)
        expansion.append({'participant_id':p,'video_id':vids[0],'proposed_role':'additional_train' if i<4 else 'new_development'})
    return {'release':RELEASE,'status':'FROZEN_TRAIN_ONLY_CONTEXT_DIAGNOSTIC','prior_lopo_audit':audit,
            'protocol_sha256':file_digest(root/PROTOCOL_REL),'annotation_sha256':file_digest(root/ANNOTATION_REL),
            'checkpoint_sha256':file_digest(root/CHECKPOINT_REL),'source_commit':PINNED_MODEL_COMMIT,
            'videos':entries,'strategies':list(STRATEGIES),'parity_tolerance':TOL,
            'expansion_proposal':expansion,'expansion_locked':False,'automatic_promotion':False,
            'independent_test':False,'note':'Fixed original anchors; short inputs centered within original window. Fusion averages full joint probabilities, not top5 scores. No model updates.'}


def audit_plan(root,plan):
    if make_plan(root)!=plan:raise ImprovementError('Frozen context plan or source evidence changed')


def result_path(root,pid):
    if pid not in FOLDS:raise ImprovementError('Only P02/P03/P04 allowed')
    return root/'reports/v200'/f'context_{pid}.json'


def source(root,plan,pid):
    result_path(root,pid);entry=next(x for x in plan['videos'] if x['participant_id']==pid)
    _,evidence=training_evidence(root);report,gt=evidence[entry['video_id']]
    return entry,report,gt


def summarize_rows(report,gt,rows):
    if set(rows)!=set(STRATEGIES):raise ImprovementError('Incomplete strategy evidence')
    base=report['raw_windows'];duration=float(report['model']['video_duration'])
    control=parity(base,rows['replay'])
    if not control['passed']:raise ImprovementError('No-update replay differs; context scores blocked')
    summaries={k:metrics(base,rows[k],gt,duration,report['event_predictions']) for k in STRATEGIES}
    if abs(summaries['replay']['delta_map'])>1e-4:raise ImprovementError('No-update temporal mAP differs; context scores blocked')
    return control,summaries


def run_native(root,plan,pid):
    import shutil,time,subprocess
    audit_plan(root,plan);target=result_path(root,pid)
    if target.exists():raise ImprovementError('Refusing overwrite of context evidence')
    entry,report,gt=source(root,plan,pid);vid=entry['video_id'];media=local_media(root,vid)
    from .epic_tsm_v080 import safe_checkpoint,load_official_tsm,decode_eight_frames,normalize_rgb_frames,rank_pair_logits,VERBS,NOUNS
    from .video_probe import probe_video
    from run_epic_tsm_v080 import model_origin
    import torch
    if not torch.cuda.is_available():raise ImprovementError('CUDA required')
    repo=root/'tools/epic100_official_action_models'
    if model_origin(repo)['commit']!=PINNED_MODEL_COMMIT:raise ImprovementError('Official source revision mismatch')
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:raise ImprovementError('FFmpeg and FFprobe required')
    meta=probe_video(media,ffprobe)
    if meta.get('probe_status')!='PROBED_UNVERIFIED' or abs(float(meta['duration_seconds'])-float(report['model']['video_duration']))>.05:raise ImprovementError('Video probe mismatch')
    model,_=load_official_tsm(repo,safe_checkpoint(root/CHECKPOINT_REL),device='cuda');model.eval()
    base=report['raw_windows'];rows={k:[] for k in STRATEGIES};timer=time.monotonic();original_logits=[]
    def logits(a,b):
        frames=decode_eight_frames(media,a,b,width=meta['width'],height=meta['height'],ffmpeg=ffmpeg)
        with torch.inference_mode():return model(normalize_rgb_frames(frames,torch).to('cuda'))
    def joint(x):
        x=x.reshape(-1)
        if x.numel()!=VERBS+NOUNS or not torch.isfinite(x).all():raise ImprovementError('Invalid logits')
        return torch.softmax(x[:VERBS],0)[:,None]*torch.softmax(x[VERBS:],0)[None,:]
    for i,row in enumerate(base,1):
        a,b=float(row['window_start']),float(row['window_end']);x=logits(a,b)
        rows['replay'].append(with_top(row,rank_pair_logits(x,torch,5)))
        original_logits.append(x.detach().cpu())
        if i%25==0 or i==len(base):print(f'V200_REPLAY: {pid} {i}/{len(base)}',flush=True)
    control=parity(base,rows['replay'])
    if not control['passed']:raise ImprovementError('No-update replay failed: '+str(control))
    # Retain original logits in memory; fusion uses complete joint distributions.
    for i,row in enumerate(base,1):
        a,b=float(row['window_start']),float(row['window_end']);original=original_logits[i-1].to('cuda')
        x2=logits(*centered_clip(a,b,2.));x1=logits(*centered_clip(a,b,1.))
        rows['short_2s'].append(with_top(row,rank_pair_logits(x2,torch,5)))
        rows['short_1s'].append(with_top(row,rank_pair_logits(x1,torch,5)))
        values,ids=((joint(original)+joint(x2)+joint(x1))/3).flatten().topk(5)
        top=[{'verb_class':int(j//NOUNS),'noun_class':int(j%NOUNS),'confidence':round(float(v),8)} for v,j in zip(values.cpu().tolist(),ids.cpu().tolist())]
        rows['fusion_4s_2s_1s'].append(with_top(row,top))
        if i%25==0 or i==len(base):print(f'V200_CONTEXT: {pid} {i}/{len(base)}',flush=True)
    control,summaries=summarize_rows(report,gt,rows)
    if file_digest(root/CHECKPOINT_REL)!=plan['checkpoint_sha256'] or file_digest(media)!=entry['media_sha256']:raise ImprovementError('Protected source changed')
    result={'release':RELEASE,'participant_id':pid,'video_id':vid,'plan_sha256':digest_dict(plan),'rows':rows,'control':control,'metrics':summaries,
            'elapsed_seconds':round(time.monotonic()-timer,3),'weights_updated':False,'automatic_promotion':False,'independent_test':False}
    write_once(target,result);return result


def audit_results(root,plan):
    audit_plan(root,plan);complete=[];missing=[]
    for pid in FOLDS:
        path=result_path(root,pid)
        if not path.exists():missing.append(pid);continue
        result=read_json(path);entry,report,gt=source(root,plan,pid)
        if (result.get('plan_sha256')!=digest_dict(plan) or result.get('participant_id')!=pid or result.get('video_id')!=entry['video_id'] or result.get('weights_updated') is not False or result.get('automatic_promotion') is not False or result.get('independent_test') is not False):raise ImprovementError('Context receipt provenance mismatch')
        control,summary=summarize_rows(report,gt,result['rows'])
        if control!=result['control'] or summary!=result['metrics']:raise ImprovementError('Context evidence metrics changed')
        complete.append({'participant_id':pid,'sha256':file_digest(path),'metrics':{k:{n:v[n] for n in ('eligible','baseline_correct','candidate_correct','delta_pair','delta_map','corrected','introduced')} for k,v in summary.items()}})
    aggregate={}
    if not missing:
        for k in STRATEGIES:
            a=[v['metrics'][k] for v in complete];aggregate[k]={'mean_delta_pair':round(sum(x['delta_pair'] for x in a)/len(a),6),'mean_delta_map':round(sum(x['delta_map'] for x in a)/len(a),6),'net_corrections':sum(x['corrected']-x['introduced'] for x in a)}
    return {'status':'TRAIN_CONTEXT_INCOMPLETE' if missing else 'TRAIN_CONTEXT_COMPLETE_EXPLORATORY','complete':complete,'missing':missing,'aggregate':aggregate,'automatic_promotion':False,'independent_test':False}
