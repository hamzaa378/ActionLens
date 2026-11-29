"""Bounded train-only proxy experiment. Originals and v320 caches are immutable."""
from pathlib import Path
import math, shutil, subprocess, time, uuid
from . import third_cache_v320 as third, expanded_cache_v260 as cache, adaptive_context_v210 as fusion
from . import dense_localization_v230 as dense, expanded_evaluation_v270 as scoring
from .training_cohort_v160 import (CohortError, read_json, write_report, canonical_sha, file_digest,
    ANNOTATION_REL, CHECKPOINT_REL, PINNED_MODEL_COMMIT)
from .video_probe import probe_video
from .epic_actions import read_actions
from .temporal_context_v200 import centered_clip

DIR=Path('reports/v330'); PLAN=DIR/'proxy_pilot_plan.json'; RESULT=DIR/'proxy_pilot_result.json'
MEDIA=Path('datasets/processed/proxies/v330')
IDS=('P22_103','P24_07'); N=48; RESERVE=10*1024**3
PROFILES={'720p30':{'height':720,'crf':22,'maxrate':'2M','bufsize':'4M'},
          '480p30':{'height':480,'crf':24,'maxrate':'800k','bufsize':'1600k'}}
POLICIES={'original_4s':[1.,0.,0.],'short_2s':[0.,1.,0.],'long70':[.7,.2,.1]}


def sample_indices(intervals,n=N):
    ids=[i for i,(a,b) in enumerate(intervals) if b-a>=4.-1e-6]
    if not ids or n<2:raise CohortError('No full anchors or invalid sample size')
    k=min(n,len(ids))
    return [ids[0]] if k==1 else [ids[i*(len(ids)-1)//(k-1)] for i in range(k)]


def make_plan(root):
    p=third.freeze(root); a=third.audit(root,p)
    if a['status']!=third.COMPLETE or read_json(root/third.REPORT)!=dict(a,run_failures=[]):
        raise CohortError('Matching completed v320 audit required')
    entries={e['video_id']:e for e in p['videos']}
    if any(v not in entries or entries[v]['role']!='additional_train' or p['all_roles'].get(v)!='additional_train' for v in IDS):
        raise CohortError('Fixed train-only pilot cohort missing')
    by_id={r['video_id']:r for r in a['complete']}
    rows=[]
    for v in IDS:
        e=entries[v]; path=cache.acq.paths(root,e)
        rows.append({'entry':e,'original_bytes':path.stat().st_size,'cache_sha256':by_id[v]['sha256'],
                     'sample_indices':sample_indices(cache.grid(e['duration'],1.))})
    return {'release':'0.33.0','status':'PROXY_PILOT_PLAN_FROZEN','v320_plan_sha256':canonical_sha(p),
            'v320_audit_sha256':file_digest(root/third.REPORT),'checkpoint_sha256':p['checkpoint_sha256'],
            'annotation_sha256':p['annotation_sha256'],'videos':rows,'profiles':PROFILES,'policies':POLICIES,
            'sampling':'48 evenly spaced complete 4s anchors per video; three fixed contexts; no label-based selection',
            'replay_max_abs_tolerance':1e-4,'min_free_bytes':RESERVE,'originals_preserved':True,
            'automatic_promotion':False,'development_labels_scored':False,'independent_test':False}


def freeze(root):
    p=make_plan(root); path=root/PLAN
    if path.exists():
        if read_json(path)!=p:raise CohortError('Frozen proxy plan changed')
    else:write_report(path,p)
    return p


def safe_path(root,rel):
    path=root/rel
    if path.resolve()!=path.absolute():raise CohortError('Redirected pilot path '+str(path))
    return path


def proxy_path(root,vid,name):
    if vid not in IDS or name not in PROFILES:raise CohortError('Unapproved proxy')
    return safe_path(root,MEDIA/(vid+'_'+name+'.mp4'))


def proxy_metadata(path,e,profile,ffprobe):
    m=probe_video(path,ffprobe)
    expected_width=round(e['width']*profile['height']/e['height']/2)*2
    if (m.get('probe_status')!='PROBED_UNVERIFIED' or m.get('height')!=profile['height'] or
        m.get('width')!=expected_width or m.get('avg_fps')!=30. or m.get('video_codec')!='h264' or
        m.get('has_audio') or m.get('video_stream_count')!=1 or abs(m['duration_seconds']-e['duration'])>.15):
        raise CohortError('Proxy metadata or timeline mismatch '+str(path))
    return m


def transcode_command(ffmpeg,source,target,profile,max_bytes):
    return [ffmpeg,'-hide_banner','-nostdin','-loglevel','error','-n','-i',str(source),'-map','0:v:0','-an',
            '-vf',f"fps=30,scale=-2:{profile['height']}:flags=bilinear",'-c:v','libx264','-preset','fast',
            '-crf',str(profile['crf']),'-maxrate',profile['maxrate'],'-bufsize',profile['bufsize'],
            '-pix_fmt','yuv420p','-movflags','+faststart','-fs',str(max_bytes),str(target)]


def ensure_proxy(root,plan,row,name,ffmpeg,ffprobe):
    e=row['entry'];vid=e['video_id'];profile=PROFILES[name];source=cache.acq.paths(root,e)
    target=proxy_path(root,vid,name); receipt=safe_path(root,DIR/(vid+'_'+name+'_media.json'))
    identity={'plan_sha256':canonical_sha(plan),'source_sha256':e['media_sha256'],'profile':name}
    if target.exists() or receipt.exists():
        if not target.is_file() or not receipt.is_file():raise CohortError('Unpaired proxy/receipt; preserve and inspect '+vid+' '+name)
        old=read_json(receipt)
        expected={**identity,'sha256':file_digest(target),'bytes':target.stat().st_size,
                  'metadata':proxy_metadata(target,e,profile,ffprobe),'encode_seconds':old['encode_seconds']}
        if expected!=old or not math.isfinite(old['encode_seconds']) or old['encode_seconds']<0:raise CohortError('Proxy receipt mismatch')
        return old
    # Reserve the full original size as a conservative upper bound for output.
    if shutil.disk_usage(root).free<RESERVE+row['original_bytes']+64*1024**2:raise CohortError('Insufficient space for bounded proxy plus reserve')
    if file_digest(source)!=e['media_sha256']:raise CohortError('Original changed')
    target.parent.mkdir(parents=True,exist_ok=True)
    stage=target.with_name(target.stem+'.partial-'+uuid.uuid4().hex+'.mp4')
    start=time.monotonic(); print('V330_PROXY: ENCODE',vid,name,flush=True)
    cp=subprocess.run(transcode_command(ffmpeg,source,stage,profile,row['original_bytes']),capture_output=True)
    elapsed=round(time.monotonic()-start,3)
    if cp.returncode:raise CohortError('FFmpeg failed; partial preserved: '+cp.stderr.decode('utf8','replace')[-400:])
    m=proxy_metadata(stage,e,profile,ffprobe)
    if stage.stat().st_size>=row['original_bytes'] or file_digest(source)!=e['media_sha256']:
        raise CohortError('Proxy not smaller or source changed; partial preserved')
    r={**identity,'sha256':file_digest(stage),'bytes':stage.stat().st_size,'metadata':m,'encode_seconds':elapsed}
    cache.acq.promote(stage,target);write_report(receipt,r);return r


def native_predictor(root,ffmpeg):
    import torch
    from .epic_tsm_v080 import safe_checkpoint,load_official_tsm,decode_eight_frames,normalize_rgb_frames
    from run_epic_tsm_v080 import model_origin
    repo=root/'tools/epic100_official_action_models'
    if not torch.cuda.is_available() or model_origin(repo)['commit']!=PINNED_MODEL_COMMIT:raise CohortError('CUDA or pinned model unavailable')
    model,_=load_official_tsm(repo,safe_checkpoint(root/CHECKPOINT_REL),device='cuda');model.eval()
    def predict(media,w,h,a,b):
        frames=decode_eight_frames(media,a,b,width=w,height=h,ffmpeg=ffmpeg)
        with torch.inference_mode():x=model(normalize_rgb_frames(frames,torch).to('cuda')).reshape(-1)
        if x.numel()!=397 or not torch.isfinite(x).all():raise CohortError('Invalid TSM logits')
        return torch.cat((torch.softmax(x[:97],0),torch.softmax(x[97:],0))).cpu().tolist()
    return predict


def replay_delta(historical,actual):
    import numpy as np
    p=fusion.probabilities(historical); q=fusion.probabilities(actual)
    delta=float(np.max(np.abs(np.asarray(historical)-np.asarray(actual))))
    def ids(x):return [(t['verb_class'],t['noun_class']) for t in fusion.top5(x)]
    pairs=[(ids(fusion.joint(x)),ids(fusion.joint(y))) for x,y in zip(p,q)]
    return {'max_abs':delta,'top1_changes':sum(x[0]!=y[0] for x,y in pairs),'top5_set_changes':sum(set(x)!=set(y) for x,y in pairs)}


def infer(root,plan,row,name,media,metadata,predict):
    e=row['entry']; vid=e['video_id']; path=safe_path(root,DIR/(vid+'_'+name+'_predictions.json'))
    intervals=cache.grid(e['duration'],1.); wanted=[list(intervals[i]) for i in row['sample_indices']]
    identity={'plan_sha256':canonical_sha(plan),'media_sha256':file_digest(media),'name':name,'video_id':vid}
    if path.exists():
        r=read_json(path)
        if r.get('identity')!=identity or canonical_sha(r['records'])!=r['records_sha256'] or [x['interval'] for x in r['records']]!=wanted or not math.isfinite(r['elapsed_seconds']) or r['elapsed_seconds']<0:raise CohortError('Pilot prediction receipt mismatch')
        for x in r['records']:fusion.probabilities(x['probabilities'])
        return r
    records=[];start=time.monotonic()
    for i,(a,b) in enumerate(wanted,1):
        ps=[predict(media,metadata['width'],metadata['height'],*c) for c in ((a,b),centered_clip(a,b,2.),centered_clip(a,b,1.))]
        fusion.probabilities(ps);records.append({'interval':[a,b],'probabilities':ps})
        if i%12==0 or i==len(wanted):print('V330_PROXY:',vid,name,f'{i}/{len(wanted)}',flush=True)
    r={'identity':identity,'records':records,'records_sha256':canonical_sha(records),'elapsed_seconds':round(time.monotonic()-start,3)}
    if file_digest(media)!=identity['media_sha256'] or file_digest(root/CHECKPOINT_REL)!=plan['checkpoint_sha256']:raise CohortError('Pilot asset changed')
    write_report(path,r);return r


def metrics(records,vid,gt):
    intervals=[tuple(r['interval']) for r in records];out={}
    for k,w in POLICIES.items():
        rows=dense.top_rows(vid,intervals,[fusion.top5(fusion.blend(fusion.probabilities(r['probabilities']),w)) for r in records])
        out[k]=scoring.recognition(rows,gt)
    return out


def run(root,mode):
    if mode not in ('plan','run'):raise CohortError('Unknown mode')
    with cache.acq.run_lock(root):
        plan=freeze(root)
        if mode=='plan':return plan
        ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe')
        if not ffmpeg or not ffprobe:raise CohortError('FFmpeg and FFprobe required')
        predict=native_predictor(root,ffmpeg);p=read_json(root/third.PLAN);results={}
        for row in plan['videos']:
            e=row['entry'];vid=e['video_id'];source=cache.acq.paths(root,e);path=cache.target(root,e,third.DIR)
            if file_digest(path)!=row['cache_sha256']:raise CohortError('Historical cache changed')
            old=cache.validate(read_json(path),p,e)
            base=infer(root,plan,row,'original',source,e,predict)
            ds=[replay_delta(old[i]['probabilities'],r['probabilities']) for i,r in zip(row['sample_indices'],base['records'])]
            parity={'max_abs':max(x['max_abs'] for x in ds),'top1_changes':sum(x['top1_changes'] for x in ds),'top5_set_changes':sum(x['top5_set_changes'] for x in ds)}
            if parity['max_abs']>plan['replay_max_abs_tolerance'] or parity['top1_changes'] or parity['top5_set_changes']:raise CohortError('Original replay parity failed: '+str(parity))
            gt=read_actions(root/ANNOTATION_REL,vid)
            result={'replay':parity,'original_bytes':row['original_bytes'],'sample_anchors':len(base['records']),
                    'original':{'elapsed_seconds':base['elapsed_seconds'],'recognition':metrics(base['records'],vid,gt)},'proxies':{}}
            for name in PROFILES:
                r=ensure_proxy(root,plan,row,name,ffmpeg,ffprobe)
                cand=infer(root,plan,row,name,proxy_path(root,vid,name),r['metadata'],predict)
                m=metrics(cand['records'],vid,gt);b=result['original']['recognition']
                result['proxies'][name]={'media':r,'reduction_fraction':1-r['bytes']/row['original_bytes'],
                    'elapsed_seconds':cand['elapsed_seconds'],'recognition':m,
                    'paired_net_correct':{k:m[k]['correct']-b[k]['correct'] for k in POLICIES}}
            results[vid]=result
        if make_plan(root)!=plan:raise CohortError('Original evidence changed during pilot')
        report={'status':'TRAIN_PROXY_PILOT_COMPLETE_NO_PROMOTION','plan_sha256':canonical_sha(plan),'per_video':results,
                'originals_preserved':True,'weights_updated':False,'development_labels_scored':False,'automatic_promotion':False,
                'independent_test':False,'temporal_map_measured':False,'note':'Sampled midpoint agreement only; sparse anchors cannot support full temporal detection metrics. Proxies are silent derivatives, not verified official media.'}
        out=root/RESULT
        if out.exists() and read_json(out)!=report:raise CohortError('Pilot result changed; refuse overwrite')
        if not out.exists():write_report(out,report)
        return report
