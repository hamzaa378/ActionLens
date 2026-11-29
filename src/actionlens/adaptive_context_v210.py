"""Exploratory, immutable temporal fusion; all decisions use predictions, not GT."""
from __future__ import annotations
from pathlib import Path
import math
from . import temporal_context_v200 as old
from .model_improvement_v180 import ImprovementError,digest_dict
from .training_cohort_v160 import read_json,file_digest,local_media,CHECKPOINT_REL,PINNED_MODEL_COMMIT
from .head_failure_v190 import FOLDS,write_once

PLAN=Path('reports/v210/adaptive_context_plan.json')
STRATEGIES=('long_weighted','two_scale','asymmetric','adaptive')
RULES={'long_weighted':[.6,.3,.1],'two_scale':[.5,.5,0.], 'asymmetric_verb':[.65,.25,.10], 'asymmetric_noun':[.30,.50,.20], 'adaptive_stable':[.75,.25,0.], 'adaptive_unstable':[1/3,1/3,1/3]}

def target(root,pid):
    if pid not in FOLDS:raise ImprovementError('Only inspected P02/P03/P04 allowed')
    return root/'reports/v210'/f'adaptive_{pid}.json'

def duration_summary(results):
    result={}
    for strategy in old.STRATEGIES:
        out={}
        for r in results:
            for key,values in r['metrics'][strategy]['duration_strata'].items():
                dst=out.setdefault(key,dict(support=0,baseline_correct=0,candidate_correct=0))
                for n in dst:dst[n]+=values[n]
        result[strategy]=out
    return result

def make_plan(root):
    prior=read_json(root/old.PLAN);audit=old.audit_results(root,prior)
    if audit['missing'] or audit['status']!='TRAIN_CONTEXT_COMPLETE_EXPLORATORY':raise ImprovementError('Complete v0.20 first')
    results=[read_json(old.result_path(root,p)) for p in FOLDS]
    return {'release':'0.21.0','status':'FROZEN_EXPLORATORY_ADAPTIVE_CONTEXT','prior_plan_sha256':digest_dict(prior),
            'prior_reports':{p:file_digest(old.result_path(root,p)) for p in FOLDS},'checkpoint_sha256':prior['checkpoint_sha256'],
            'rules':RULES,'strategies':list(STRATEGIES),'participants':list(FOLDS),'prior_duration_summary':duration_summary(results),
            'expansion_proposal':prior['expansion_proposal'],'automatic_promotion':False,'independent_test':False,'weights_updated':False,
            'note':'Rules fixed after reviewing v0.20. Exploratory only. Gate checks whether both adjacent original 4s verb predictions agree with current verb; endpoints are unstable. No ground truth in fusion.'}

def validate_plan(root,plan):
    if plan!=make_plan(root):raise ImprovementError('Adaptive plan or source evidence changed')

def gate(base,i):
    return 0<i<len(base)-1 and base[i-1]['verb_class']==base[i]['verb_class']==base[i+1]['verb_class']

def probabilities(entry):
    import numpy as np
    if not isinstance(entry,list) or len(entry)!=3:raise ImprovementError('Expected three scales')
    out=[]
    for x in entry:
        if not isinstance(x,list) or len(x)!=397:raise ImprovementError('Expected 397 marginal probabilities')
        p=np.asarray(x,dtype=np.float64)
        if p.shape!=(397,) or not np.all(np.isfinite(p)) or np.any(p<0) or np.any(p>1):raise ImprovementError('Invalid marginal probabilities')
        if abs(p[:97].sum()-1)>1e-5 or abs(p[97:].sum()-1)>1e-5:raise ImprovementError('Marginal probabilities not normalized')
        out.append((p[:97],p[97:]))
    return out

def joint(p):
    return p[0][:,None]*p[1][None,:]

def blend(ps,weights):
    return sum(w*joint(p) for w,p in zip(weights,ps))

def top5(matrix):
    import numpy as np
    flat=matrix.reshape(-1)
    # Stable descending probability with class-index tie break.
    idx=np.argsort(-flat,kind='stable')[:5]
    return [{'verb_class':int(i//300),'noun_class':int(i%300),'confidence':round(float(flat[i]),8)} for i in idx]

def generate(base,cache):
    if len(cache)!=len(base) or not base:raise ImprovementError('Incomplete marginal cache')
    rows={k:[] for k in old.STRATEGIES+STRATEGIES};stable_count=0
    for i,(r,entry) in enumerate(zip(base,cache)):
        ps=probabilities(entry);stable=gate(base,i);stable_count+=stable
        mats={k:joint(p) for k,p in zip(old.STRATEGIES[:3],ps)}
        mats['fusion_4s_2s_1s']=blend(ps,[1/3]*3)
        for k in ('long_weighted','two_scale'):mats[k]=blend(ps,RULES[k])
        v=sum(w*p[0] for w,p in zip(RULES['asymmetric_verb'],ps));n=sum(w*p[1] for w,p in zip(RULES['asymmetric_noun'],ps))
        mats['asymmetric']=joint((v,n));mats['adaptive']=blend(ps,RULES['adaptive_stable' if stable else 'adaptive_unstable'])
        for k,m in mats.items():rows[k].append(old.with_top(r,top5(m)))
    return rows,stable_count

def score(root,plan,pid,cache):
    prior=read_json(root/old.PLAN);entry,report,gt=old.source(root,prior,pid)
    historical=read_json(old.result_path(root,pid));base=report['raw_windows']
    rows,count=generate(base,cache);control={k:old.parity(historical['rows'][k],rows[k]) for k in old.STRATEGIES}
    if not all(v['passed'] for v in control.values()):raise ImprovementError('Historical full-context reconstruction failed: '+str(control))
    summaries={k:old.metrics(base,rows[k],gt,float(report['model']['video_duration']),report['event_predictions']) for k in STRATEGIES}
    return {'release':'0.21.0','participant_id':pid,'video_id':entry['video_id'],'plan_sha256':digest_dict(plan),'control':control,'stable_anchors':count,
            'total_anchors':len(base),'cache':cache,'metrics':summaries,'weights_updated':False,'automatic_promotion':False,'independent_test':False}

def run_native(root,plan,pid):
    import shutil
    validate_plan(root,plan);path=target(root,pid)
    if path.exists():raise ImprovementError('Refusing overwrite of adaptive evidence')
    prior=read_json(root/old.PLAN);entry,report,_=old.source(root,prior,pid);media=local_media(root,entry['video_id'])
    from .epic_tsm_v080 import safe_checkpoint,load_official_tsm,decode_eight_frames,normalize_rgb_frames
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
    def probs(a,b):
        frames=decode_eight_frames(media,a,b,width=meta['width'],height=meta['height'],ffmpeg=ffmpeg)
        with torch.inference_mode():x=model(normalize_rgb_frames(frames,torch).to('cuda')).reshape(-1)
        if x.numel()!=397 or not torch.isfinite(x).all():raise ImprovementError('Invalid logits')
        return torch.cat((torch.softmax(x[:97],0),torch.softmax(x[97:],0))).cpu().tolist()
    cache=[];base=report['raw_windows']
    for i,r in enumerate(base,1):
        a,b=float(r['window_start']),float(r['window_end']);cache.append([probs(a,b),probs(*old.centered_clip(a,b,2)),probs(*old.centered_clip(a,b,1))])
        if i%25==0 or i==len(base):print(f'V210_CACHE: {pid} {i}/{len(base)}',flush=True)
    if file_digest(root/CHECKPOINT_REL)!=plan['checkpoint_sha256'] or file_digest(media)!=entry['media_sha256']:raise ImprovementError('Protected asset changed')
    validate_plan(root,plan);result=score(root,plan,pid,cache);write_once(path,result);return result

def audit(root,plan):
    validate_plan(root,plan);complete=[];missing=[]
    for p in FOLDS:
        path=target(root,p)
        if not path.exists():missing.append(p);continue
        result=read_json(path)
        if score(root,plan,p,result['cache'])!=result:raise ImprovementError('Adaptive evidence changed')
        complete.append({'participant_id':p,'sha256':file_digest(path),'metrics':result['metrics'],'stable_anchors':result['stable_anchors'],'total_anchors':result['total_anchors']})
    aggregate={}
    if not missing:
        for k in STRATEGIES:
            ms=[r['metrics'][k] for r in complete];n=sum(m['eligible'] for m in ms)
            aggregate[k]={'eligible':n,'baseline_correct':sum(m['baseline_correct'] for m in ms),'candidate_correct':sum(m['candidate_correct'] for m in ms),'net_corrections':sum(m['corrected']-m['introduced'] for m in ms),'mean_delta_pair':round(sum(m['delta_pair'] for m in ms)/len(ms),6),'mean_delta_map':round(sum(m['delta_map'] for m in ms)/len(ms),6)}
    return {'status':'ADAPTIVE_COMPLETE_EXPLORATORY' if not missing else 'ADAPTIVE_INCOMPLETE','complete':complete,'missing':missing,'aggregate':aggregate,'automatic_promotion':False,'independent_test':False}
