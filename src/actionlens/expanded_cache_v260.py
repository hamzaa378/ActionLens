"""Unattended inference on verified expansion media; no labels, fitting or promotion."""
from pathlib import Path
import shutil,time,math
from . import batch_acquisition_v250 as acq
from .training_cohort_v160 import (CohortError,read_json,file_digest,canonical_sha,write_report,CHECKPOINT_REL,ANNOTATION_REL,PINNED_MODEL_COMMIT)
from .dense_localization_v230 import grid
from .temporal_context_v200 import centered_clip
from .adaptive_context_v210 import probabilities

PLAN=Path('reports/v260/expanded_cache_plan.json')
REPORT=Path('reports/v260/expanded_cache_audit.json')
EXPECTED_CHECKPOINT='b56b6e7210c89e7dfc93daadafa90fda9d4ea73dfec7e9d3399240bca664139c'


def make_plan(root):
    p=acq.checked_plan(root); receipt=read_json(root/acq.REPORT)
    if p['count']!=5 or receipt.get('status')!='ALL_BATCH_MEDIA_VERIFIED' or receipt.get('plan_fingerprint')!=p['fingerprint'] or receipt.get('failures')!=[]:
        raise CohortError('Complete five-video acquisition audit required')
    ffprobe=shutil.which('ffprobe')
    if not ffprobe:raise CohortError('FFprobe required')
    by_id={r['video_id']:r for r in receipt['verified']}
    if len(receipt['verified'])!=5 or set(by_id)!={r['video_id'] for r in p['videos']}:raise CohortError('Receipt coverage mismatch')
    entries=[]
    for row in p['videos']:
        vid=row['video_id']; actual=acq.media_receipt(acq.paths(root,row),row,ffprobe)
        if actual!=by_id[vid]:raise CohortError('Acquisition receipt changed '+vid)
        duration=float(actual['video']['duration_seconds']); intervals=grid(duration,1.)
        entries.append({**row,'media_sha256':actual['sha256'],'duration':duration,'width':actual['video']['width'],'height':actual['video']['height'],'anchors':len(intervals)})
    if file_digest(root/CHECKPOINT_REL)!=EXPECTED_CHECKPOINT:raise CohortError('Original checkpoint mismatch')
    return {'release':'0.26.0','acquisition_fingerprint':p['fingerprint'],'annotation_sha256':file_digest(root/ANNOTATION_REL),'checkpoint_sha256':EXPECTED_CHECKPOINT,'source_commit':PINNED_MODEL_COMMIT,'stride':1.,'scales':[4.,2.,1.],'videos':entries,'labels_scored':False,'automatic_promotion':False,'independent_test':False}


def freeze(root):
    p=make_plan(root);target=root/PLAN
    if target.exists():
        if read_json(target)!=p:raise CohortError('Frozen expansion cache plan changed')
    else:write_report(target,p)
    return p


def target(root,entry,directory=Path('reports/v260')):return root/directory/('cache_'+entry['video_id']+'.json')


def identity(plan,entry):return {'plan_sha256':canonical_sha(plan),'video_id':entry['video_id'],'media_sha256':entry['media_sha256']}


def validate(result,plan,entry,partial=False):
    if result.get('identity')!=identity(plan,entry):raise CohortError('Cache identity mismatch')
    records=result['records'];intervals=grid(entry['duration'],1.)
    if not isinstance(records,list) or len(records)>len(intervals) or (not partial and len(records)!=len(intervals)):
        raise CohortError('Cache coverage mismatch')
    if result.get('records_sha256')!=canonical_sha(records):raise CohortError('Cache digest mismatch')
    for r,interval in zip(records,intervals):
        if r['interval']!=list(interval):raise CohortError('Cache interval mismatch')
        probabilities(r['probabilities'])
    elapsed=result['elapsed_seconds']
    if not isinstance(elapsed,(int,float)) or not math.isfinite(elapsed) or elapsed<0:raise CohortError('Invalid elapsed time')
    return records


def envelope(plan,entry,records,elapsed):
    return {'identity':identity(plan,entry),'records':records,'records_sha256':canonical_sha(records),'elapsed_seconds':round(elapsed,3)}


def collect(root,plan,entry,predict,*,directory=Path('reports/v260'),progress_prefix='V260_CACHE'):
    """Injectable prediction function; shared implementation for native and offline tests."""
    path=target(root,entry,directory);journal=path.with_suffix('.partial.json')
    if path.exists():
        result=read_json(path);validate(result,plan,entry);return result
    records=[];elapsed=0.
    if journal.exists():
        partial=read_json(journal);records=validate(partial,plan,entry,True);elapsed=partial['elapsed_seconds']
    intervals=grid(entry['duration'],1.);start=time.monotonic()
    for i,(a,b) in enumerate(intervals[len(records):],len(records)+1):
        clips=[(a,b),centered_clip(a,b,2.),centered_clip(a,b,1.)];memo={}
        for c in clips:
            if c not in memo:memo[c]=predict(*c)
        ps=[memo[c] for c in clips];probabilities(ps)
        records.append({'interval':[a,b],'probabilities':ps})
        if i%25==0 or i==len(intervals):
            write_report(journal,envelope(plan,entry,records,elapsed+time.monotonic()-start))
            print(f"{progress_prefix}: {entry['video_id']} {i}/{len(intervals)}",flush=True)
    result=envelope(plan,entry,records,elapsed+time.monotonic()-start);validate(result,plan,entry)
    # Publish only after verifying source media and checkpoint again.
    if file_digest(acq.paths(root,entry))!=entry['media_sha256'] or file_digest(root/CHECKPOINT_REL)!=plan['checkpoint_sha256']:
        raise CohortError('Protected asset changed during inference')
    if path.exists():raise CohortError('Completed cache already exists')
    write_report(path,result);return result


def native_predictor(root):
    import torch
    from .epic_tsm_v080 import safe_checkpoint,load_official_tsm,decode_eight_frames,normalize_rgb_frames
    from run_epic_tsm_v080 import model_origin
    repo=root/'tools/epic100_official_action_models';ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg or not torch.cuda.is_available():raise CohortError('CUDA and FFmpeg required')
    if model_origin(repo)['commit']!=PINNED_MODEL_COMMIT:raise CohortError('Official model revision mismatch')
    model,_=load_official_tsm(repo,safe_checkpoint(root/CHECKPOINT_REL),device='cuda');model.eval()
    def bind(entry):
        media=acq.paths(root,entry)
        def predict(a,b):
            frames=decode_eight_frames(media,a,b,width=entry['width'],height=entry['height'],ffmpeg=ffmpeg)
            with torch.inference_mode():x=model(normalize_rgb_frames(frames,torch).to('cuda')).reshape(-1)
            if x.numel()!=397 or not torch.isfinite(x).all():raise CohortError('Invalid original TSM logits')
            return torch.cat((torch.softmax(x[:97],0),torch.softmax(x[97:],0))).cpu().tolist()
        return predict
    return bind


def audit(root,plan,*,directory=Path('reports/v260')):
    complete=[];missing=[];invalid=[]
    for e in plan['videos']:
        path=target(root,e,directory);vid=e['video_id']
        if not path.exists():missing.append(vid);continue
        try:
            result=read_json(path);records=validate(result,plan,e)
            complete.append({'video_id':vid,'role':e['role'],'anchors':len(records),'sha256':file_digest(path),'elapsed_seconds':result['elapsed_seconds']})
        except (ValueError,KeyError,TypeError,OSError) as exc:invalid.append({'video_id':vid,'reason':str(exc)})
    return {'status':'ALL_EXPANSION_CACHES_VERIFIED' if not missing and not invalid else 'EXPANSION_CACHE_INCOMPLETE','complete':complete,'missing':missing,'invalid':invalid,'labels_scored':False,'weights_updated':False,'automatic_promotion':False,'independent_test':False}


def run(root,mode):
    # Shares the acquisition lock, so media cannot be acquired concurrently by v250.
    with acq.run_lock(root):
        plan=freeze(root)
        if mode=='plan':return plan
        failures=[]
        if mode=='run':
            bind=None
            for e in plan['videos']:
                try:
                    if target(root,e).exists():validate(read_json(target(root,e)),plan,e);print('V260_CACHE: VERIFIED_SKIP '+e['video_id'],flush=True);continue
                    if bind is None:bind=native_predictor(root)
                    collect(root,plan,e,bind(e))
                except (ValueError,RuntimeError,KeyError,TypeError,OSError) as exc:
                    failures.append({'video_id':e['video_id'],'reason':str(exc)[:500]});print('V260_CACHE_FAILED:',failures[-1],flush=True)
        result=audit(root,plan);result['run_failures']=failures;write_report(root/REPORT,result);return result
