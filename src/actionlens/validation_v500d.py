"""Staged, local held-out validation. No automatic model promotion or downloads.
Project-held-out is not equivalent to independently verified backbone-unseen.
"""
from pathlib import Path
import csv, math, re, shutil, time, zipfile, random, json
import numpy as np
from . import learned_v480 as v, advanced_v490 as a, interaction_v500b as b, summary_v500c as s, custom_video_v390 as native
from . import review_v500c as review
from . import expanded_cache_v260, adaptive_context_v210, temporal_context_v200, dense_localization_v230, epic_tsm_v080, action_eval, performance_v110, training_cohort_v160, video_probe, epic_actions, foundation
from .training_cohort_v160 import (file_digest, canonical_sha, read_json, write_report, CHECKPOINT_REL, ANNOTATION_REL, PINNED_MODEL_COMMIT)
from .video_probe import probe_video
from .action_eval import detection_metrics, validate_predictions
from .foundation import parse_hhmmss
from .epic_actions import Action

METHODS=('reference','equal_scale','factorized')
SUMMARY=('uniform','semantic_factorized','continuity_factorized','semantic_equal_scale','semantic_consensus')
VAL=ANNOTATION_REL.with_name('EPIC_100_validation.csv')
MAX_VIDEOS=3; MAX_ANCHORS=1800
require=s.require

# Scope the expanded identifier support to this stage. Historical modules are
# fingerprinted in prior research plans and must not be silently changed.
VIDEO_ID_RE = re.compile(r"(P[0-9]{2})_[0-9]+", re.ASCII)
# Match the same grammar in report names, without interpreting a longer
# participant token or a non-ASCII numeric suffix as a valid ID.
EXPOSURE_ID_RE = re.compile(r"(?<![A-Za-z0-9])P[0-9]{2}_[0-9]+(?![0-9])", re.ASCII)

def participant(video_id):
    match = VIDEO_ID_RE.fullmatch(video_id) if isinstance(video_id, str) else None
    require(match is not None, 'Invalid EPIC video identifier: '+repr(video_id))
    return match.group(1)

def local_media(root, video_id):
    pid = participant(video_id)
    parent = root/'datasets/epic_kitchens/videos_download/EPIC-KITCHENS'/pid/'videos'
    for suffix in ('.MP4', '.mp4'):
        path = parent/(video_id+suffix)
        if path.is_file() and not path.is_symlink() and path.stat().st_size > 0:
            return path
    return None

def read_validation_actions(path, video_id):
    """Strict selected-video annotation reader; accepts variable-width ASCII-digit suffixes.

    Called only during scoring, never during inventory/fitting/inference.
    Keep the historical Action representation and timestamp semantics.
    """
    pid = participant(video_id)
    out = []
    with path.open('r', newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        required = {'video_id','narration_id','start_timestamp','stop_timestamp',
                    'verb','noun','verb_class','noun_class'}
        require(required <= set(reader.fieldnames or []), 'Validation CSV lacks action labels')
        for line, row in enumerate(reader, 2):
            if (row.get('video_id') or '').strip() != video_id:
                continue
            try:
                require(not row.get('participant_id') or row['participant_id'].strip()==pid, 'Participant mismatch')
                start, end = parse_hhmmss(row['start_timestamp']), parse_hhmmss(row['stop_timestamp'])
                vi, ni = int(row['verb_class']), int(row['noun_class'])
                verb, noun, narr = row['verb'].strip(), row['noun'].strip(), row['narration_id'].strip()
                require(math.isfinite(start) and math.isfinite(end) and 0 <= start < end and
                        0 <= vi < v.V and 0 <= ni < v.N and verb and noun and narr, 'Invalid action values')
                out.append(Action(video_id,narr,start,end,verb,noun,vi,ni))
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f'Bad validation action at CSV line {line}: {exc}') from exc
    require(out, 'No validation annotations for '+video_id)
    return sorted(out, key=lambda x:(x.video_id,x.start,x.end,x.narration_id))

def implementations():
    return {Path(m.__file__).name:file_digest(Path(m.__file__)) for m in (v,a,b,s,native,review,expanded_cache_v260,adaptive_context_v210,temporal_context_v200,dense_localization_v230,epic_tsm_v080,action_eval,performance_v110,training_cohort_v160,video_probe,epic_actions,foundation)} | {Path(__file__).name:file_digest(Path(__file__))}

def metadata(path):
    out=set()
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);require('video_id' in (r.fieldnames or []),'Missing video IDs')
        for line, row in enumerate(r, 2):
            try:
                vid=(row.get('video_id') or '').strip();pid=participant(vid)
                require(not row.get('participant_id') or row['participant_id'].strip()==pid,'Participant mismatch')
                out.add(vid)
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f'{path.name}: CSV line {line}: {exc}') from exc
    require(out,'Empty metadata');return out

def project_exclusions(root,roles):
    known=set(roles)|set(v.VIDEOS)|{'P01_11'}
    # Conservative path-name scan, not a complete historical exposure audit.
    for folder in ('outputs','reports'):
        p=root/folder
        if p.exists():
            for x in p.rglob('*'):
                known.update(EXPOSURE_ID_RE.findall(x.name))
    return sorted({participant(k) for k in known})

def choose(rows,limit=MAX_VIDEOS,budget=MAX_ANCHORS):
    require(type(limit)==int and 1<=limit<=MAX_VIDEOS and type(budget)==int and 1<=budget<=MAX_ANCHORS,'Invalid resource budget')
    chosen=[];seen=set();total=0
    for row in sorted(rows,key=lambda r:(r['train_participant_overlap'],r['video_id'])):
        if row['status']!='AVAILABLE' or row['participant_id'] in seen or total+row['anchors']>budget:continue
        chosen.append(row);seen.add(row['participant_id']);total+=row['anchors']
        if len(chosen)>=limit:break
    return chosen

def inventory(root):
    train=root/ANNOTATION_REL;val=root/VAL;roles_path=root/v.third.PLAN
    missing=[p.relative_to(root).as_posix() for p in (train,val,roles_path) if not p.is_file()]
    if missing:return {'status':'BLOCKED_MISSING_METADATA','missing':missing,'candidates':[],'selected':[],'gpu_inference_calls':0,'independent_test':False}
    tr=metadata(train);va=metadata(val);require(not tr&va,'Train/validation video overlap');roles=read_json(roles_path)['all_roles'];excluded=project_exclusions(root,roles);tp={participant(k) for k in tr};ffprobe=shutil.which('ffprobe');rows=[]
    for vid in sorted(va):
        pid=participant(vid);media=local_media(root,vid);r=dict(video_id=vid,participant_id=pid,train_participant_overlap=pid in tp,status='EXCLUDED_PROJECT_PARTICIPANT' if pid in excluded else 'MISSING_MEDIA')
        if pid not in excluded and media is not None:
            if not ffprobe:r['status']='MISSING_FFPROBE'
            else:
                m=probe_video(media,ffprobe);d=m.get('duration_seconds',0)
                if m['probe_status']=='PROBED_UNVERIFIED' and 10<=d<=1200 and m['video_stream_count']==1 and m['width']>0 and m['height']>0:
                    r.update(status='AVAILABLE',duration=d,anchors=len(v.cache.grid(d,1.)),width=m['width'],height=m['height'],media_relative=media.relative_to(root).as_posix(),size_bytes=media.stat().st_size)
                else:r['status']='UNSUITABLE_MEDIA'
        rows.append(r)
    selected=choose(rows);return dict(status='PREFLIGHT_READY' if selected else 'BLOCKED_NO_ELIGIBLE_LOCAL_VIDEO',candidates=rows,selected=selected,excluded_project_participants=excluded,official_train_participants=sorted(tp),metadata_hashes={'train':file_digest(train),'validation':file_digest(val),'roles':file_digest(roles_path)},anchor_budget=MAX_ANCHORS,video_budget=MAX_VIDEOS,gpu_inference_calls=0,independent_test=False,limitations=['Metadata IDs and local filenames only; prior exposure outside recorded roles/path names is not verified.','Official validation video membership does not prove the backbone never saw that participant.','Local file name and probe do not independently authenticate dataset origin.'])

def frozen_dev(root):
    for p in sorted((root/'reports/v500b').glob('**/frozen.json')):
        if file_digest(p)==s.FROZEN_SHA:return read_json(p)
    raise ValueError('Exact v500b frozen development predictions missing')

def fit_final(data,labels,dev):
    ids=sorted(data);require(set(ids)==set(dev['folds']),'Development cohort mismatch');cals={}
    for name in METHODS:
        scores=[];correct=[]
        for vid in ids:
            f=dev['folds'][vid];require(f['held_out']==vid and set(f['training'])==set(ids)-{vid},'Invalid development fold');p=f['predictions'][name];ok=labels[vid]>=0;require(len(p['labels'])==len(p['raw_confidence'])==len(ok),'Development prediction length mismatch');scores.extend(np.asarray(p['raw_confidence'])[ok]);correct.extend(np.asarray(p['labels'])[ok]==labels[vid][ok])
        cals[name]=v.calibrator(scores,correct)
    model=b.factor_fit(data,labels,ids)
    return {'training_ids':ids,'verb':model['verb'].tolist(),'noun':model['noun'].tolist(),'prior':model['base']['prior'].tolist(),'calibration':cals}

def freeze(root,out,confirm_unused=False,limit=MAX_VIDEOS,budget=MAX_ANCHORS,reviewed_inventory=None,inventory_sha=None):
    require(confirm_unused,'Explicit declaration required: selected participants not previously inspected outside recorded history');require(not out.exists(),'Protocol already exists');inv=inventory(root);chosen=choose(inv['candidates'],limit,budget);require(chosen,'No eligible local evaluation media; inspect preflight');require(reviewed_inventory is not None and file_digest(reviewed_inventory)==inventory_sha,'Reviewed inventory SHA required');reviewed=read_json(reviewed_inventory);require(reviewed['metadata_hashes']==inv['metadata_hashes'] and choose(reviewed['candidates'],limit,budget)==chosen,'Selection changed since inventory; run preflight again')
    require(file_digest(root/CHECKPOINT_REL)==v.cache.EXPECTED_CHECKPOINT,'Wrong backbone checkpoint')
    dev=frozen_dev(root);data,labels,_,plan,_=a.load(root);model=fit_final(data,labels,dev);entries=[]
    for r in chosen:
        path=root/r['media_relative'];require(path.resolve()==path.absolute() and path.stat().st_size==r['size_bytes'],'Media changed or redirected');entries.append({**r,'media_sha256':file_digest(path)})
    require(len({r['media_sha256'] for r in entries})==len(entries) and not {r['media_sha256'] for r in entries}&set(plan['media_hashes'].values()),'Duplicate development/evaluation media')
    require(inv['metadata_hashes']==metadata_hashes(root),'Metadata changed')
    out.mkdir(parents=True);write_report(out/'model.json',model)
    p=dict(status='FROZEN_PROJECT_HELDOUT_PROTOCOL',videos=entries,metadata_hashes=inv['metadata_hashes'],excluded_project_participants=inv['excluded_project_participants'],training_ids=sorted(data),development_frozen_sha256=s.FROZEN_SHA,development_plan_sha256=v.PLAN_SHA,reviewed_inventory_sha256=inventory_sha,model_sha256=file_digest(out/'model.json'),checkpoint_sha256=v.cache.EXPECTED_CHECKPOINT,model_commit=PINNED_MODEL_COMMIT,implementations=implementations(),numpy=np.__version__,recognition_methods=list(METHODS),summary_methods=list(SUMMARY),ratio=.15,anchor_budget=budget,video_budget=limit,maximum_clip_calls=3*sum(r['anchors'] for r in entries),backbone_training_participants_verified=False,operator_declares_previously_unused=True,independent_test=False,labels_scored=False,automatic_promotion=False)
    write_report(out/'protocol.json',p);return {'status':p['status'],'protocol_sha256':file_digest(out/'protocol.json'),'videos':[r['video_id'] for r in entries],'anchors':sum(r['anchors'] for r in entries),'maximum_clip_calls':p['maximum_clip_calls'],'independent_test':False}

def metadata_hashes(root):return {'train':file_digest(root/ANNOTATION_REL),'validation':file_digest(root/VAL),'roles':file_digest(root/v.third.PLAN)}

def checked(root,folder,expected):
    p=read_json(folder/'protocol.json');require(file_digest(folder/'protocol.json')==expected,'Protocol SHA mismatch');require(p['implementations']==implementations() and p['numpy']==np.__version__ and p['metadata_hashes']==metadata_hashes(root),'Code/environment/metadata changed');require(file_digest(folder/'model.json')==p['model_sha256'] and file_digest(root/CHECKPOINT_REL)==p['checkpoint_sha256'],'Model/checkpoint changed');require(p['recognition_methods']==list(METHODS) and p['summary_methods']==list(SUMMARY) and p['ratio']==.15 and p['labels_scored'] is False,'Protocol configuration mismatch');rows=p['videos'];require(1<=len(rows)<=p['video_budget']<=MAX_VIDEOS and sum(r['anchors'] for r in rows)<=p['anchor_budget']<=MAX_ANCHORS,'Budget exceeded');require(len({r['participant_id'] for r in rows})==len(rows) and not {r['participant_id'] for r in rows}&set(p['excluded_project_participants']),'Participant overlap');return p,read_json(folder/'model.json')

def predict_features(d,model):
    ix=d['ids'];m=d['mask'];prior=np.asarray(model['prior']);verb=np.asarray(model['verb']);noun=np.asarray(model['noun']);require(prior.shape==(v.V*v.N,) and verb.shape==noun.shape==(d['expanded'].shape[-1],) and all(np.isfinite(x).all() for x in (prior,verb,noun)),'Invalid model arrays')
    base=v.log(d['base']);z=base+.5*np.einsum('ijk,k->ij',d['expanded'],verb)+.5*np.einsum('ijk,k->ij',d['expanded'],noun)+.22*prior[ix];out={}
    for name,score in zip(METHODS,(base,v.log(d['equal']),z)):
        score=np.where(m,score,-1e9);j=score.argmax(1);r=np.arange(len(j));raw=d['base'][r,j] if name=='reference' else v.softmax(score)[r,j];out[name]=dict(labels=ix[r,j].tolist(),raw_confidence=raw.tolist(),confidence=v.calibrated(raw,model['calibration'][name]).tolist())
    return out

def plans_for(d,p):
    fac=s.timeline(d,p['factorized'],p['equal_scale']);eq=s.timeline(d,p['equal_scale'],p['factorized']);plans={}
    for name,rows,mode in [('uniform',fac,'uniform'),('semantic_factorized',fac,'semantic'),('continuity_factorized',fac,'continuity'),('semantic_equal_scale',eq,'semantic'),('semantic_consensus',fac,'consensus')]:
        spans=s.select(rows,d,mode);plans[name]={'segments':[dict(start=x,end=y) for x,y in spans],**s.metrics(fac,spans,d)}
    return dict(duration=d,plans=plans)

def infer(root,folder,expected,authorize=False):
    p,model=checked(root,folder,expected);dest=folder/'predictions.json';require(not dest.exists(),'Predictions already frozen; use score');require(shutil.disk_usage(folder).free>=2*1024**3,'2 GiB free required');start=time.perf_counter();videos={};summaries={};calls=0;assets=None
    with native.lock(folder/'inference.lock'):
        for row in p['videos']:
            vid=row['video_id'];media=root/row['media_relative'];require(media.resolve()==media.absolute() and file_digest(media)==row['media_sha256'],'Source media changed');job=folder/'cache'/vid;job.mkdir(parents=True,exist_ok=True)
            identity=dict(protocol_sha256=expected,media_sha256=row['media_sha256'],checkpoint_sha256=p['checkpoint_sha256'],model_commit=p['model_commit'],implementations=p['implementations'],device='cuda')
            # Bind cache to native runtime and ffmpeg binary, even on a resumed invocation.
            ffmpeg,ffprobe=native.require_video_tools();identity['ffmpeg_sha256']=file_digest(Path(ffmpeg));import torch;identity['torch']=str(torch.__version__)
            cp=job/'recognition_cache.json';existing=read_json(cp) if cp.exists() else None
            if existing:require(existing['identity']==identity,'Cache environment changed')
            complete=existing is not None and len(existing['records'])==row['anchors'];require(complete or authorize,'Cache incomplete; use explicit --authorize-inference (no downloads)')
            predictor=None
            def lazy(x,y):
                nonlocal predictor,assets,calls
                require(authorize,'Inference not authorized')
                if predictor is None:
                    if assets is None:assets=native.native_assets(root,'cuda')
                    ckpt,repo,device,*_=assets;predictor=native.native_predict(ckpt,repo,device,media,row,ffmpeg)
                calls+=1;return predictor(x,y)
            records=native.records_for(job,identity,row['duration'],lazy);require(len(records)==row['anchors'] and file_digest(media)==row['media_sha256'],'Cache coverage or source mismatch');features=a.cached_features(records,row['duration'],job/'features.npz',{'cache_sha256':file_digest(cp),'implementations':p['implementations'],'numpy':np.__version__})[0];pred=predict_features(features,model);videos[vid]=dict(duration=row['duration'],media_sha256=row['media_sha256'],cache_sha256=file_digest(cp),windows=features['windows'],predictions=pred);summaries[vid]=plans_for(row['duration'],pred)
        checked(root,folder,expected);result=dict(status='FROZEN_PROJECT_HELDOUT_PREDICTIONS',protocol_sha256=expected,videos=videos,summary_plans={'videos':summaries},new_clip_calls=calls,elapsed_seconds=time.perf_counter()-start,labels_scored=False,independent_test=False,automatic_promotion=False);write_report(dest,result)
    return {'status':result['status'],'predictions_sha256':file_digest(dest),'new_clip_calls':calls,'videos':list(videos),'independent_test':False}

def bootstrap(rows,seed=500):
    n=len(rows);d=np.asarray([(x['factorized']['correct']-x['reference']['correct'],x['eligible']) for x in rows]);rng=np.random.default_rng(seed);ix=rng.integers(0,n,(2000,n));r=d[ix].sum(1);return {'pooled_gain':float(d[:,0].sum()/d[:,1].sum()),'participant_mean_gain':float(np.mean(d[:,0]/d[:,1])),'descriptive_cluster_interval_95':np.quantile(r[:,0]/r[:,1],[.025,.975]).tolist() if n>=3 else None,'clusters':n,'seed':seed,'resamples':2000,'confirmatory':False}

def evaluate(frozen,truth):
    per={};all_y=[];all_p={k:[] for k in METHODS};all_s={k:[] for k in METHODS};maps={k:[] for k in METHODS}
    for vid,x in frozen['videos'].items():
        d={'duration':x['duration'],'windows':x['windows']};gt=truth[vid];require(gt and all(g.end<=d['duration']+.25 for g in gt),'Annotation duration mismatch');y=v.attach_labels(d,gt);ok=y>=0;require(ok.any(),'No eligible anchors');t=y[ok];all_y.extend(t.tolist());row={'eligible':int(ok.sum())};base=np.asarray(x['predictions']['reference']['labels'])[ok]==t
        for k in METHODS:
            z=x['predictions'][k];p=np.asarray(z['labels'])[ok];conf=np.asarray(z['confidence'])[ok];hit=p==t;all_p[k].extend(p.tolist());all_s[k].extend(conf.tolist());m=detection_metrics(gt,validate_predictions(v.events(d,z['labels'],z['raw_confidence']),video_id=vid,duration=d['duration']))['mean_map'];maps[k].append(m);row[k]=dict(correct=int(hit.sum()),accuracy=float(hit.mean()),corrected=int((hit&~base).sum()),introduced=int((base&~hit).sum()),internal_map=m)
        per[vid]=row
    y=np.asarray(all_y);agg={}
    for k in METHODS:
        p=np.asarray(all_p[k]);agg[k]=dict(action=v.class_metrics(y.tolist(),p.tolist()),verb=v.class_metrics((y//v.N).tolist(),(p//v.N).tolist()),noun=v.class_metrics((y%v.N).tolist(),(p%v.N).tolist()),confidence=v.confidence_metrics(p==y,all_s[k]),selective_prediction=a.selectivity(y,p,all_s[k]),mean_video_internal_map=float(np.mean(maps[k])))
    summary=s.aggregate(frozen['summary_plans'],truth);summary['limitations']=['Annotation coverage and predicted completeness are proxies, not human summary quality.','Exact 15% plans; no video encoding or human ratings performed.'];return dict(eligible=len(y),aggregate=agg,per_video=per,paired_factorized_reference=bootstrap(list(per.values())),summary=summary)

def score(root,folder,expected,pred_sha):
    p,_=checked(root,folder,expected);fp=folder/'predictions.json';require(file_digest(fp)==pred_sha and not (folder/'score.json').exists(),'Prediction hash mismatch or score already exists');f=read_json(fp);require(f['protocol_sha256']==expected and f['labels_scored'] is False and set(f['videos'])=={r['video_id'] for r in p['videos']},'Frozen predictions mismatch')
    for r in p['videos']:
        vid=r['video_id'];x=f['videos'][vid];require(file_digest(root/r['media_relative'])==r['media_sha256'] and x['media_sha256']==r['media_sha256'] and x['duration']==r['duration'] and x['windows']==[list(w) for w in v.cache.grid(r['duration'],1.)] and file_digest(folder/'cache'/vid/'recognition_cache.json')==x['cache_sha256'],'Cache lineage mismatch');require(set(x['predictions'])==set(METHODS),'Wrong prediction methods')
        require(set(f['summary_plans']['videos'])==set(f['videos']),'Summary cohort mismatch')
        for z in x['predictions'].values():require(len(z['labels'])==len(z['confidence'])==len(z['raw_confidence'])==r['anchors'] and all(type(k)==int and 0<=k<v.V*v.N for k in z['labels']) and all(math.isfinite(c) and 0<=c<=1 for c in z['confidence']+z['raw_confidence']),'Invalid prediction')
        expected_plans=plans_for(r['duration'],x['predictions']);require(expected_plans==f['summary_plans']['videos'][vid],'Summary replay mismatch')
    truth={vid:read_validation_actions(root/VAL,vid) for vid in f['videos']};result=evaluate(f,truth);require(metadata_hashes(root)==p['metadata_hashes'] and file_digest(fp)==pred_sha,'Scoring inputs changed');result.update(status='PROJECT_HELDOUT_VALIDATION_NO_PROMOTION',protocol_sha256=expected,predictions_sha256=pred_sha,independent_test=False,official_score=False,automatic_promotion=False,limitations=['Operator-declared project-held-out participants; backbone training exposure not independently verified.','Small local availability-selected cohort; not representative or confirmatory.','Internal temporal mAP and correctness AUROC/AP, not official challenge scores.','No human preference or encoded-output evaluation.']);write_report(folder/'score.json',result);return result

def bundle(folder,dest):
    require(not dest.exists(),'Evidence exists');names=[n for n in ('inventory.json','protocol.json','model.json','predictions.json','score.json') if (folder/n).is_file()];require(names,'No evidence');manifest=''.join(f'{file_digest(folder/n)}  {n}\n' for n in names)
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for n in names:z.write(folder/n,n)
        z.writestr('SHA256SUMS.txt',manifest)
    return {'evidence':str(dest),'sha256':file_digest(dest),'files':len(names)}


def review_pack(folder,pred_sha,vid,out,reviewer='reviewer01',seed=500):
    fp=folder/'predictions.json';require(file_digest(fp)==pred_sha,'Frozen prediction hash mismatch');f=read_json(fp);require(vid in f['videos'] and not out.exists() and bool(re.fullmatch(r'[A-Za-z0-9_-]{1,40}',reviewer)),'Invalid review request');plan=f['summary_plans'];x=plan['videos'][vid];names=list(SUMMARY);random.Random(seed).shuffle(names);mapping={f'Summary {i+1}':n for i,n in enumerate(names)};variants={k:x['plans'][n]['segments'] for k,n in mapping.items()};d=x['duration']
    for spans in variants.values():s.validate([(z['start'],z['end']) for z in spans],d,d*.15)
    data=dict(schema='actionlens-v500c-preview-ratings-v1',video_id=vid,duration=d,plan_sha256=canonical_sha(plan),variants=variants,dims=list(review.DIMS));data['review_id']=canonical_sha(dict(data=data,reviewer=reviewer,seed=seed));out.mkdir(parents=True);write_report(out/'private_mapping.json',dict(mapping=mapping,reviewer=reviewer,data=data,source_sha256=f['videos'][vid]['media_sha256'],predictions_sha256=pred_sha));payload=json.dumps(data,ensure_ascii=True).replace('<','\\u003c');(out/'review.html').write_text(review.PAGE.replace('VIDEO',vid).replace('PAYLOAD',payload),encoding='utf-8');return dict(status='BLIND_PREVIEW_READY_NOT_HUMAN_VALIDATED',video_id=vid,variants=len(variants),review_id=data['review_id'])
