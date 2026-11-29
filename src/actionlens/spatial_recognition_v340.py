"""Training-only spatial view ablation on original verified video, no weight changes."""
from pathlib import Path
import math, shutil, subprocess, time
from . import third_cache_v320 as third, expanded_cache_v260 as cache
from . import proxy_pilot_v330 as pilot, adaptive_context_v210 as fusion
from . import dense_localization_v230 as dense, expanded_evaluation_v270 as scoring
from .training_cohort_v160 import (CohortError, read_json, write_report, file_digest,
    canonical_sha, CHECKPOINT_REL, ANNOTATION_REL, PINNED_MODEL_COMMIT)
from .epic_actions import read_actions
from .performance_v110 import _gt_alignment
from .temporal_context_v200 import centered_clip
from .epic_tsm_v080 import center_crop_shape

DIR=Path('reports/v340'); PLAN=DIR/'spatial_plan.json'; RESULT=DIR/'spatial_result.json'
VIEWS=('center','side_a','side_b','zoom'); N=64
TEMPORAL={'4s':[1.,0.,0.],'2s':[0.,1.,0.],'long70':[.7,.2,.1]}
SPATIAL={'center':[1.,0.,0.,0.], 'panorama':[.5,.25,.25,0.], 'multiscale':[.4,.2,.2,.2]}
# Same temporal weights for every view. Joint mixture does not multiply unrelated view marginals.
POLICIES=tuple(f'{s}_{t}' for s in SPATIAL for t in TEMPORAL)+('noun_spatial_long70',)
TOL=1e-4

def make_plan(root):
    p=third.freeze(root); audit=third.audit(root,p)
    if audit['status']!=third.COMPLETE or read_json(root/third.REPORT)!=dict(audit,run_failures=[]):
        raise CohortError('Completed v320 audit required')
    dig={r['video_id']:r['sha256'] for r in audit['complete']}
    rows=[]
    for e in p['videos']:
        if e['role']!='additional_train' or p['all_roles'].get(e['video_id'])!='additional_train':
            raise CohortError('Non-training video in spatial cohort')
        rows.append({'entry':e,'cache_sha256':dig[e['video_id']],
                     'sample_indices':pilot.sample_indices(cache.grid(e['duration'],1.),N)})
    if not rows:raise CohortError('Empty spatial cohort')
    return {'release':'0.34.0','status':'SPATIAL_PLAN_FROZEN','v320_plan_sha256':canonical_sha(p),
            'v320_audit_sha256':file_digest(root/third.REPORT),'checkpoint_sha256':p['checkpoint_sha256'],
            'annotation_sha256':p['annotation_sha256'],'views':list(VIEWS),'temporal':TEMPORAL,'spatial':SPATIAL,
            'policies':list(POLICIES),'videos':rows,'replay_tolerance':TOL,'sample_size':N,
            'zoom_crop':160,'crop_size':224,'short_side':256,'development_labels_scored':False,
            'weights_updated':False,'automatic_promotion':False,'independent_test':False}

def freeze(root):
    plan=make_plan(root); path=pilot.safe_path(root,PLAN)
    if path.exists():
        if read_json(path)!=plan:raise CohortError('Frozen spatial plan changed')
    else:write_report(path,plan)
    return plan

def crop_boxes(w,h):
    if min(w,h)<224:raise CohortError('Invalid scaled frame size')
    x=(w-224)//2;y=(h-224)//2
    if w>=h:a=(0,y);b=(w-224,y)
    else:a=(x,0);b=(x,h-224)
    z=((w-160)//2,(h-160)//2)
    return {'center':(x,y,x+224,y+224),'side_a':(*a,a[0]+224,a[1]+224),
            'side_b':(*b,b[0]+224,b[1]+224),'zoom':(*z,z[0]+160,z[1]+160)}

def crop_views(raw):
    import numpy as np
    from PIL import Image
    if raw.ndim!=4 or raw.shape[-1]!=3 or raw.dtype!=np.uint8 or not 1<=len(raw)<=8:
        raise CohortError('Invalid RGB frame array')
    _,h,w,_=raw.shape;out={}
    for name,box in crop_boxes(w,h).items():
        frames=[]
        for frame in raw:
            img=Image.fromarray(frame,'RGB').crop(box)
            if name=='zoom':img=img.resize((224,224),Image.Resampling.BILINEAR)
            frames.append(np.asarray(img,dtype=np.uint8).copy())
        while len(frames)<8:frames.append(frames[-1].copy())
        out[name]=np.stack(frames).transpose(0,3,1,2).copy()
    return out

def decode_views(media,a,b,w,h,ffmpeg):
    import numpy as np
    if not media.is_file() or not (0<=a<b) or not all(map(math.isfinite,(a,b))):raise CohortError('Invalid media bounds')
    w,h=center_crop_shape(w,h);fps=8/(b-a)
    cmd=[ffmpeg,'-hide_banner','-nostdin','-loglevel','error','-ss',f'{a:.5f}',
         '-i',str(media),'-t',f'{b-a:.5f}','-map','0:v:0','-an','-vf',
         f'fps={fps:.9f},scale={w}:{h}:flags=bilinear,format=rgb24',
         '-frames:v','8','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    cp=subprocess.run(cmd,capture_output=True,timeout=180);size=w*h*3
    if cp.returncode or not cp.stdout or len(cp.stdout)%size or len(cp.stdout)//size>8:
        raise CohortError('Spatial decode failed: '+cp.stderr.decode('utf8','replace')[-400:])
    return crop_views(np.frombuffer(cp.stdout,dtype=np.uint8).reshape(-1,h,w,3))

def native_predictor(root):
    import torch
    from .epic_tsm_v080 import safe_checkpoint, load_official_tsm, normalize_rgb_frames
    from run_epic_tsm_v080 import model_origin
    ffmpeg=shutil.which('ffmpeg');repo=root/'tools/epic100_official_action_models'
    if not ffmpeg or not torch.cuda.is_available() or model_origin(repo)['commit']!=PINNED_MODEL_COMMIT:
        raise CohortError('CUDA, FFmpeg and pinned model required')
    model,_=load_official_tsm(repo,safe_checkpoint(root/CHECKPOINT_REL),device='cuda');model.eval()
    def bind(e):
        media=cache.acq.paths(root,e)
        def predict(a,b):
            frames=decode_views(media,a,b,e['width'],e['height'],ffmpeg);out={}
            # Separate forwards preserve the original batch-size-one numerical path.
            with torch.inference_mode():
                for name in VIEWS:
                    x=model(normalize_rgb_frames(torch.from_numpy(frames[name]),torch).to('cuda')).reshape(-1)
                    if x.numel()!=397 or not torch.isfinite(x).all():raise CohortError('Invalid logits')
                    out[name]=torch.cat((torch.softmax(x[:97],0),torch.softmax(x[97:],0))).cpu().tolist()
            return out
        return predict
    return bind

def validate_views(v):
    if set(v)!=set(VIEWS):raise CohortError('Spatial view coverage mismatch')
    return {k:fusion.probabilities(v[k]) for k in VIEWS}

def top_policies(v):
    ps=validate_views(v);out={}
    for s,sw in SPATIAL.items():
        for t,tw in TEMPORAL.items():
            matrix=sum(w*fusion.blend(ps[k],tw) for k,w in zip(VIEWS,sw) if w)
            out[f'{s}_{t}']=fusion.top5(matrix)
    # Nouns benefit from wider context; verbs remain on official center view.
    tw=TEMPORAL['long70'];sw=SPATIAL['multiscale']
    matrix=sum(tw[i]*fusion.joint((ps['center'][i][0],sum(w*ps[k][i][1] for k,w in zip(VIEWS,sw)))) for i in range(3))
    out['noun_spatial_long70']=fusion.top5(matrix)
    return out

def validate(r,identity,wanted,old,indices,partial=False):
    if r.get('identity')!=identity or canonical_sha(r['records'])!=r.get('records_sha256'):
        raise CohortError('Spatial receipt mismatch')
    records=r['records'];n=len(records)
    if n>len(wanted) or (not partial and n!=len(wanted)) or not math.isfinite(r['elapsed_seconds']) or r['elapsed_seconds']<0:
        raise CohortError('Incomplete spatial receipt')
    for i,x in enumerate(records):
        if x['interval']!=wanted[i]:raise CohortError('Spatial anchor mismatch')
        validate_views(x['views'])
        d=pilot.replay_delta(old[indices[i]]['probabilities'],x['views']['center'])
        if d['max_abs']>TOL or d['top1_changes'] or d['top5_set_changes']:raise CohortError('Center replay parity failed: '+str(d))
    return records

def collect(root,plan,row,old,predict):
    e=row['entry'];vid=e['video_id'];media=cache.acq.paths(root,e)
    path=pilot.safe_path(root,DIR/f'{vid}_spatial.json');journal=pilot.safe_path(root,DIR/f'{vid}_spatial.partial.json')
    indices=row['sample_indices'];wanted=[list(cache.grid(e['duration'],1.)[i]) for i in indices]
    identity={'plan_sha256':canonical_sha(plan),'media_sha256':e['media_sha256'],'cache_sha256':row['cache_sha256'],'video_id':vid}
    def envelope(records,elapsed):return {'identity':identity,'records':records,'records_sha256':canonical_sha(records),'elapsed_seconds':round(elapsed,3)}
    if path.exists():
        r=read_json(path);validate(r,identity,wanted,old,indices);return r
    records=[];elapsed=0.
    if journal.exists():
        r=read_json(journal);records=validate(r,identity,wanted,old,indices,True);elapsed=r['elapsed_seconds']
    start=time.monotonic()
    for i,(a,b) in enumerate(wanted[len(records):],len(records)):
        views={k:[] for k in VIEWS}
        for c in ((a,b),centered_clip(a,b,2.),centered_clip(a,b,1.)):
            x=predict(*c)
            if set(x)!=set(VIEWS):raise CohortError('Incomplete prediction views')
            for k in VIEWS:views[k].append(x[k])
        validate_views(views);d=pilot.replay_delta(old[indices[i]]['probabilities'],views['center'])
        if d['max_abs']>TOL or d['top1_changes'] or d['top5_set_changes']:raise CohortError('Center replay parity failed: '+str(d))
        records.append({'interval':[a,b],'views':views})
        if (i+1)%16==0 or i+1==len(wanted):
            write_report(journal,envelope(records,elapsed+time.monotonic()-start));print('V340_SPATIAL:',vid,f'{i+1}/{len(wanted)}',flush=True)
    r=envelope(records,elapsed+time.monotonic()-start);validate(r,identity,wanted,old,indices)
    if file_digest(media)!=e['media_sha256'] or file_digest(root/CHECKPOINT_REL)!=plan['checkpoint_sha256']:
        raise CohortError('Original assets changed')
    if path.exists():raise CohortError('Completed spatial receipt already exists')
    write_report(path,r);return r

def compare(rows,baseline,gt):
    if len(rows)!=len(baseline):raise CohortError('Unpaired comparison length')
    corrected=introduced=0
    for r,b in zip(rows,baseline):
        if (r['window_start'],r['window_end'])!=(b['window_start'],b['window_end']):raise CohortError('Unpaired comparison')
        g,_=_gt_alignment(r,gt)
        if g is None:continue
        pair=(g.verb_class,g.noun_class)
        a=(r['verb_class'],r['noun_class'])==pair;z=(b['verb_class'],b['noun_class'])==pair
        corrected+=a and not z;introduced+=z and not a
    return {'corrected':corrected,'introduced':introduced,'net_correct':corrected-introduced}

def metrics(records,vid,gt):
    if not gt or any(g.video_id!=vid or not (0<=g.verb_class<97 and 0<=g.noun_class<300) for g in gt):raise CohortError('Missing or misaligned training labels')
    tops=[top_policies(x['views']) for x in records];intervals=[tuple(x['interval']) for x in records]
    rows={k:dense.top_rows(vid,intervals,[t[k] for t in tops]) for k in POLICIES}
    out={}
    for k,r in rows.items():
        base='center_'+k.rsplit('_',1)[-1];m=scoring.recognition(r,gt);b=scoring.recognition(rows[base],gt)
        if m['eligible']!=b['eligible']:raise CohortError('Unpaired eligible support')
        out[k]={**m,'baseline':base,**compare(r,rows[base],gt)}
    return out

def aggregate(per):
    out={}
    for k in POLICIES:
        ms=[r['metrics'][k] for r in per.values()];eligible=sum(x['eligible'] for x in ms)
        sums={field:sum(x[field] for x in ms) for field in ('eligible','correct','verb_correct','noun_correct','top5_correct','corrected','introduced','net_correct')}
        out[k]={**sums,'agreement':sums['correct']/eligible if eligible else None,
                'mean_participant_agreement':sum(x['agreement'] for x in ms if x['eligible'])/sum(bool(x['eligible']) for x in ms) if eligible else None,
                'participants_improved':sum(x['net_correct']>0 for x in ms),'participants_worsened':sum(x['net_correct']<0 for x in ms)}
    return out

def run(root,mode):
    if mode not in ('plan','run','audit'):raise CohortError('Invalid spatial mode')
    with cache.acq.run_lock(root):
        plan=freeze(root)
        if mode=='plan':return plan
        if shutil.disk_usage(root).free<2*1024**3:raise CohortError('2 GiB reserve required')
        p=read_json(root/third.PLAN);per={};bind=None
        for row in plan['videos']:
            e=row['entry'];vid=e['video_id'];path=cache.target(root,e,third.DIR)
            if file_digest(path)!=row['cache_sha256']:raise CohortError('Historical cache changed')
            old=cache.validate(read_json(path),p,e)
            def predict(*args):
                nonlocal bind
                if mode=='audit':raise CohortError('Completed spatial receipt required for audit')
                if bind is None:bind=native_predictor(root)
                return bind(e)(*args)
            if mode=='audit' and not (root/DIR/f'{vid}_spatial.json').exists():raise CohortError('Missing completed receipt '+vid)
            r=collect(root,plan,row,old,predict)
            gt=read_actions(root/ANNOTATION_REL,vid)
            ds=[pilot.replay_delta(old[i]['probabilities'],x['views']['center']) for i,x in zip(row['sample_indices'],r['records'])]
            parity={'max_abs':max(d['max_abs'] for d in ds),'top1_changes':sum(d['top1_changes'] for d in ds),'top5_set_changes':sum(d['top5_set_changes'] for d in ds)}
            per[vid]={'anchors':len(r['records']),'elapsed_seconds':r['elapsed_seconds'],'receipt_sha256':file_digest(root/DIR/f'{vid}_spatial.json'),
                      'center_replay':parity,'metrics':metrics(r['records'],vid,gt)}
        if make_plan(root)!=plan:raise CohortError('Original evidence changed')
        result={'status':'TRAIN_SPATIAL_COMPLETE_NO_PROMOTION','plan_sha256':canonical_sha(plan),'per_video':per,'aggregate':aggregate(per),
                'weights_updated':False,'development_labels_scored':False,'automatic_promotion':False,'independent_test':False,
                'temporal_map_measured':False,'note':'Fixed sparse training anchors; clip-level recognition only, no spatial boxes or temporal detection mAP.'}
        out=pilot.safe_path(root,RESULT)
        if out.exists() and read_json(out)!=result:raise CohortError('Spatial result changed')
        if not out.exists():write_report(out,result)
        return result
