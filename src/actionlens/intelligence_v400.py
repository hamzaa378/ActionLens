"""Experimental additive v0.40 analysis. All scores are proxies; no default promotion."""
from collections import Counter
from pathlib import Path
import bisect, math, copy, hashlib, json, re, shutil, subprocess, tempfile, html, csv, random
import numpy as np
from . import custom_video_v390 as old, semantic_summary_v380 as sem, interaction_timeline_v360 as dense, interaction_detection_v370 as det
from .training_cohort_v160 import canonical_sha, file_digest, read_json, write_report
from .video_baseline import decode_gray_samples, require_video_tools, encode_highlights
from .video_probe import probe_video
from .epic_actions import read_class_map
require=old.require
POLICIES=('reference','balanced','event_coverage','continuity')
RULES={'min_ratio':.05,'max_ratio':.30,'shift_pixels':5,'min_texture':.025,'min_gain':.12,'track_iou':.15,'track_gap':2,'max_segments':120,'min_clip':1.,'max_clip':10.}

def translation(a,b):
    """Small integer translation on central crop, robust median brightness removal.
    Returns current-frame displacement relative to previous; reject ambiguous/low texture.
    """
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    require(a.shape==b.shape==(36,64) and np.isfinite(a).all() and np.isfinite(b).all(),'Invalid motion arrays')
    p=a[5:-5,5:-5];texture=float(np.std(p));scores=[]
    for dy in range(-5,6):
        for dx in range(-5,6):
            q=b[5+dy:31+dy,5+dx:59+dx];delta=q-p;delta-=np.median(delta)
            scores.append((float(np.mean(np.minimum(abs(delta),.25))),abs(dx)+abs(dy),dx,dy))
    scores.sort();best=scores[0];zero=next(s[0] for s in scores if s[2:]==(0,0));gain=(zero-best[0])/max(zero,1e-9)
    unique=next((s[0] for s in scores if abs(s[2]-best[2])+abs(s[3]-best[3])>2),best[0])-best[0]
    reliable=texture>=RULES['min_texture'] and gain>=RULES['min_gain'] and unique>=.003 and best[1]>0 and max(abs(best[2]),abs(best[3]))<5
    dx,dy=(best[2],best[3]) if reliable else (0,0)
    q=b[5+dy:31+dy,5+dx:59+dx];res=q-p;res-=np.median(res);r=abs(res);raw=abs(b-a)
    return {'dx':dx/64,'dy':dy/36,'accepted':bool(reliable),'gain':round(float(gain),6),'residual':round(float(r.mean()),8),'lower_residual':round(float(r[13:].mean()),8),'raw_change':round(float(raw.mean()),8),'relative_lower_change':round(max(0.,float(r[13:].mean()-r.mean())),8)}

def motion_profile(frames):
    dense.motion_profile(frames) # validates timestamp/grid
    out=[];prev=None
    for f in frames:
        x=np.frombuffer(f.grayscale,dtype=np.uint8).reshape(36,64)/255.
        z=translation(prev,x) if prev is not None else dict(dx=0.,dy=0.,accepted=False,gain=0.,residual=0.,lower_residual=0.,raw_change=0.,relative_lower_change=0.)
        out.append({'time':f.timestamp,**z,'global_change':z['residual'],'lower_change':z['lower_residual']});prev=x
    return out

def nearest(rows,t):
    return min(rows,key=lambda r:abs(r['time']-t))

def tracks(frames,duration,motion=None):
    """One-to-one same-category box association with bounded gaps and translation.
    Proximity evidence uses fingertips, not confirmed contact or hand identity.
    """
    det.validate_frames(frames,duration);active={};history={};out=[];next_id=0;motion=motion or []
    for f in frames:
        t=f['time'];active={k:v for k,v in active.items() if t-v['time']<=RULES['track_gap']};objects=[o for o in f['objects'] if o['label'].lower()!='person'];options=[]
        for i,o in enumerate(objects):
            for k,p in active.items():
                if p['label']!=o['label']:continue
                shifts=[nearest(motion,u) for u in range(p['time']+1,t+1)] if motion else []
                dx=sum(s['dx'] for s in shifts if s['accepted']);dy=sum(s['dy'] for s in shifts if s['accepted']);b=p['box'];pred=[b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy];iou=det.iou(pred,o['box'])
                if iou>=RULES['track_iou']:options.append((-iou,k,i))
        used=set();matched={}
        for _,k,i in sorted(options):
            if k not in used and i not in matched:matched[i]=k;used.add(k)
        observations=[]
        for i,o in enumerate(objects):
            if i in matched:k=matched[i]
            else:k=next_id;next_id+=1
            b=o['box'];area=(b[2]-b[0])*(b[3]-b[1]);distance=min([det.distance(h[j],b) for h in f['hands'] for j in (4,8,12,16,20)]+[1.]);near=distance<=.06
            prior=active.get(k);streak=(prior['streak']+1 if prior and prior['time']==t-1 else 1) if near else 0
            score=o['score']*max(0.,1-distance/.06)*min(1.,.25/max(area,1e-9))*(1. if streak>=2 else .35)
            row={**o,'track_id':k,'time':t,'streak':streak,'support':round(score,8)};active[k]=row;history.setdefault(k,[]).append(row);observations.append(row)
        out.append({'time':t,'observations':observations,'support':max([o['support'] for o in observations]+[0.])})
    return out,[{'id':k,'label':v[0]['label'],'start':v[0]['time'],'end':min(duration,v[-1]['time']+1),'observations':len(v),'near_observations':sum(o['streak']>0 for o in v)} for k,v in sorted(history.items())]

def refine(rows,track_rows,nouns):
    """Retain reference or existing supported temporal candidate; soft evidence, no label input."""
    result=copy.deepcopy(rows);changes=[]
    for r in result:
        base=r['reference'];cand=r['candidate'];obs=nearest(track_rows,r['center'])['observations'] if track_rows else []
        def support(p):return max([o['support'] for o in obs if sem.compatible(o['label'],p['noun_class'],nouns)]+[0.])
        a,b=support(base),support(cand);ratio=cand['confidence']/max(base['confidence'],1e-9)
        use=dense.pair(base)!=dense.pair(cand) and (ratio>=.75 or (ratio>=.55 and b-a>=.10)) and a-b<.20
        r['candidate']=cand if use else base;r['changed']=use;r['interaction']=b if use else a
        if use:changes.append({'index':r['index'],'start':r['start'],'end':r['end'],'reference':base,'candidate':cand,'score_ratio':ratio,'reference_support':a,'candidate_support':b})
    return result,changes

def refine_boundaries(rows,motion):
    """Small boundary shifts toward the stronger nearby motion sample. No change to labels.
    Use only transition boundaries with moderate confidence, strong residual contrast;
    preserve at least 0.25s per adjacent cell. Approximate, not subframe ground truth.
    """
    rows=copy.deepcopy(rows);adjustments=[]
    for a,b in zip(rows,rows[1:]):
        if dense.pair(a['candidate'])==dense.pair(b['candidate']):continue
        t=a['end'];left=nearest(motion,a['center']);right=nearest(motion,b['center'])
        if left['time']==right['time'] or min(a['candidate']['confidence'],b['candidate']['confidence'])<.35:continue
        l=left.get('residual',left['global_change']);r=right.get('residual',right['global_change'])
        if abs(l-r)<.06:continue
        shift=max(-.25,min(.25,.25*(r-l)/max(l+r,1e-9)));edge=round(max(a['start']+.25,min(b['end']-.25,t+shift)),6)
        if abs(edge-t)<.01 or edge-a['start']<.25-1e-7 or b['end']-edge<.25-1e-7:continue
        a['end']=b['start']=edge;adjustments.append({'before':t,'after':edge,'left_residual':l,'right_residual':r})
    return rows,adjustments

def cells_from(rows,policy='candidate'):
    return [{'start':r['start'],'end':r['end'],**r[policy],'motion':min(1.,r['motion']['relative_lower_change']/.1),'interaction':r.get('interaction',0.)} for r in rows]

def metrics(cells,segments,duration,ratio):
    sem.validate_cells(cells,duration);last=0.;total=0.;mass=Counter();conf=0.;runs=0;prev=None;ends=[c['end'] for c in cells];complete=0.
    events=[]
    for c in cells:
        if events and dense.pair(c)==events[-1][2]:events[-1]=(events[-1][0],c['end'],events[-1][2])
        else:events.append((c['start'],c['end'],dense.pair(c)))
    for s in segments:
        a,b=s['start'],s['end'];require(0<=a<b<=duration and a>=last-1e-8,'Invalid segments');m,c,_,_=sem.describe(cells,a,b,ends);mass.update(m);conf+=c*(b-a);total+=b-a;runs+=prev is None or a>prev+1e-7;prev=last=b
    require(total<=duration*ratio+1e-7,'Budget exceeded')
    for a,b,_ in events:
        n=sum(sem.overlap(a,b,s['start'],s['end']) for s in segments);complete+=n>=.5*(b-a)
    return {'target_seconds':duration*ratio,'selected_seconds':total,'unused_seconds':max(0.,duration*ratio-total),'distinct_pairs':sum(v>=.5-1e-8 for v in mass.values()),'continuous_runs':runs,'mean_confidence':conf/max(total,1e-9),'predicted_events_half_covered':complete,'predicted_events':len(events),'covered_quarters':sum(any(sem.overlap(s['start'],s['end'],q*duration/4,(q+1)*duration/4)>0 for s in segments) for q in range(4))}

def optimize(cells,duration,ratio,policy):
    sem.validate_cells(cells,duration);require(RULES['min_ratio']<=ratio<=RULES['max_ratio'] and policy in POLICIES,'Invalid policy or ratio')
    # Reference at nondefault ratio is a comparable heuristic, not the historical selector.
    weights={'reference':(.55,.20,0.,.15,.0,.10,.0),'balanced':(.48,.22,.18,.05,.03,.04,.08),'event_coverage':(.38,.16,.34,.05,.03,.04,.06),'continuity':(.55,.12,.18,.06,.03,.06,.18)}[policy]
    ends=[c['end'] for c in cells];events=[]
    for c in cells:
        if events and dense.pair(c)==events[-1][2]:events[-1]=(events[-1][0],c['end'],events[-1][2])
        else:events.append((c['start'],c['end'],dense.pair(c)))
    evends=[e[1] for e in events]
    def item(a,b):
        m,c,mo,it=sem.describe(cells,a,b,ends);i=bisect.bisect_right(evends,a);comp=0.
        while i<len(events) and events[i][0]<b:
            x,y,_=events[i];n=sem.overlap(a,b,x,y);comp+=n*n/(y-x);i+=1
        return a,b,m,c,mo,it,comp/(b-a)
    pool=[item(a,b) for a,b,*_ in sem.candidates(cells,duration)];seen=Counter();quarters=Counter();selected=[];remaining=duration*ratio
    def score(x):
        a,b,m,c,mo,it,comp=x;dt=b-a;q=min(3,int(4*(a+b)/2/duration));nov=sum(v/(1+seen[k]/3)**.5 for k,v in m.items())/dt
        components=[c,nov,comp,mo,it,1/(1+quarters[q])**.5,-1/dt];value=sum(w*z for w,z in zip(weights,components))-.25*max(0.,.30-c)
        return value,components
    def add(x):
        nonlocal remaining
        a,b,m,c,mo,it,comp=x;s,parts=score(x);selected.append({'start':a,'end':b,'score':s,'components':dict(zip(('confidence','novelty','completeness','motion','interaction','time','cut_cost'),parts))});seen.update(m);quarters[min(3,int(4*(a+b)/2/duration))]+=1;remaining-=b-a
    while remaining>=2.5-1e-8 and len(selected)<RULES['max_segments']-1:
        feasible=[x for x in pool if x[1]-x[0]<=remaining+1e-8]
        if not feasible:break
        x=max(feasible,key=lambda x:(round(score(x)[0],12),x[1]-x[0],-x[0]));add(x);pool=[p for p in pool if sem.overlap(x[0],x[1],p[0],p[1])<1e-8]
    if remaining>=.5 and len(selected)<RULES['max_segments']:
        ordered=sorted(selected,key=lambda x:x['start']);choices=[]
        for a,b in zip([0.]+[x['end'] for x in ordered],[x['start'] for x in ordered]+[duration]):
            length=min(remaining,b-a,10.)
            if length<.5:continue
            for start in sorted({a,b-length,*[c['start'] for c in cells if a<=c['start']<=b-length]}):choices.append(item(start,min(b,start+length)))
        if choices:add(max(choices,key=lambda x:(round(score(x)[0],12),-x[0])))
    require(selected,'No feasible summary');merged=[]
    for s in sorted(selected,key=lambda x:x['start']):
        if merged and abs(merged[-1]['end']-s['start'])<1e-8:merged[-1]['end']=s['end']
        else:merged.append({'start':s['start'],'end':s['end']})
    return {'segments':merged,'decisions':selected,**metrics(cells,merged,duration,ratio)}

def reliability(samples):
    """Binary top-label correctness reliability; no fitting or calibration."""
    require(all(0<=c<=1 and isinstance(y,bool) for c,y in samples),'Invalid reliability inputs');n=len(samples);bins=[]
    for i in range(10):
        p=[(c,y) for c,y in samples if min(9,int(c*10))==i];bins.append({'lower':i/10,'upper':(i+1)/10,'count':len(p),'mean_score':sum(c for c,y in p)/len(p) if p else None,'accuracy':sum(y for c,y in p)/len(p) if p else None})
    return {'count':n,'brier':sum((c-y)**2 for c,y in samples)/n if n else None,'ece':sum(b['count']*abs(b['mean_score']-b['accuracy']) for b in bins if b['count'])/n if n else None,'bins':bins}

def analyze(rows,frames,motion,duration,nouns,ratio=.15,reference_segments=None):
    require(rows and motion and RULES['min_ratio']<=ratio<=RULES['max_ratio'],'Missing evidence or invalid ratio')
    require(all(math.isfinite(x['time']) and 0<=x['time']<=duration+1 and all(math.isfinite(x[k]) for k in ('dx','dy','global_change','lower_change','relative_lower_change')) for x in motion) and all(a['time']<b['time'] for a,b in zip(motion,motion[1:])) and motion[0]['time']<=.51 and motion[-1]['time']>=duration-1.51,'Invalid motion coverage')
    rows=copy.deepcopy(rows)
    for r in rows:r['motion']=nearest(motion,r['center'])
    observations,tracklist=tracks(frames,duration,motion);refined,changes=refine(rows,observations,nouns)
    refined,adjustments=refine_boundaries(refined,motion);base=cells_from(rows,'reference');candidate=cells_from(refined);plans={}
    for name in POLICIES:
        c=base if name=='reference' else candidate
        if name=='reference' and abs(ratio-.15)<1e-10 and reference_segments:
            plans[name]={'segments':reference_segments,'decisions':[],'historical_reference':True,**metrics(c,reference_segments,duration,ratio)}
        else:plans[name]=optimize(c,duration,ratio,name)
    return {'plans':plans,'events':dense.events(refined,'candidate'),'reference_events':dense.events(rows,'reference'),'changes':changes,'boundary_adjustments':adjustments,'reference_rows':rows,'tracks':tracklist,'observations':observations,'motion':motion,'motion_accepted':sum(x['accepted'] for x in motion),'rows':refined}

def render(media,dest,segments,duration,ratio,ffmpeg,ffprobe):
    require(dest.resolve()!=media.resolve() and not dest.exists(),'Refuse overwrite')
    total=sum(s['end']-s['start'] for s in segments);budget=duration*ratio
    require(RULES['min_ratio']<=ratio<=RULES['max_ratio'] and segments and total<=budget+1e-7 and all(0<=s['start']<s['end']<=duration for s in segments) and all(a['end']<=b['start']+1e-8 for a,b in zip(segments,segments[1:])),'Invalid render plan')
    src=probe_video(media,ffprobe);require(src['probe_status']=='PROBED_UNVERIFIED' and src['duration_seconds']==duration,'Source metadata mismatch');digest=file_digest(media);audio=src['has_audio']
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        raw=Path(td)/'raw.mp4';encode_highlights(media,raw,segments,ffmpeg,audio=audio);meta=probe_video(raw,ffprobe);trimmed=False
        if meta.get('duration_seconds',math.inf)>budget:
            for safety in (.15,.30,.50):
                cap=min(total,budget)-safety;require(cap>0,'Budget too short');out=Path(td)/'trim.mp4';cmd=[ffmpeg,'-nostdin','-y','-loglevel','error','-i',str(raw),'-t',f'{cap:.6f}','-map','0:v:0','-c:v','libx264','-preset','veryfast','-crf','24']+(['-map','0:a:0','-c:a','aac'] if audio else ['-an'])
                subprocess.run(cmd+['-movflags','+faststart',str(out)],check=True,timeout=1800);meta=probe_video(out,ffprobe)
                if meta.get('duration_seconds',math.inf)<=budget:raw=out;trimmed=True;break
        require(meta.get('probe_status')=='PROBED_UNVERIFIED' and meta['has_audio']==audio and 0<meta['duration_seconds']<=budget and abs(meta['duration_seconds']-total)<=max(.7,len(segments)*.06),'Output duration/audio mismatch')
        require(file_digest(media)==digest,'Original changed');raw.rename(dest)
    return {'source_sha256':digest,'summary_sha256':file_digest(dest),'segments_sha256':canonical_sha(segments),'actual_seconds':meta['duration_seconds'],'planned_seconds':total,'target_seconds':budget,'summary_has_audio':audio,'trimmed_for_budget':trimmed}

def vocabulary(root,identity):
    paths=[root/'datasets/epic_kitchens/annotations_source'/f'EPIC_100_{n}_classes.csv' for n in ('verb','noun')]
    require([file_digest(p) for p in paths]==identity['model']['class_hashes'],'Vocabulary fingerprint mismatch')
    verbs,nouns=map(read_class_map,paths);require(set(verbs)==set(range(97)) and set(nouns)==set(range(300)),'Incomplete vocabulary');return verbs,nouns

def job_path(root,version,job):
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,48}',job),'Invalid job name');return dense.pilot.safe_path(root.resolve(),Path('outputs')/version/job)

def build(root,media,base_job,job,ratio=.15,policies=('reference','balanced')):
    """Reuse audited v390 inference; decode original for new motion only. Atomic new job."""
    root=root.resolve();media=media.resolve();require(policies and len(set(policies))==len(policies) and set(policies)<=set(POLICIES),'Invalid render policies')
    old.audit_custom(root,base_job,media);base=job_path(root,'v390',base_job);dest=job_path(root,'v400',job);dest.parent.mkdir(parents=True,exist_ok=True);require(not dest.exists(),'Output exists; choose new job')
    ffmpeg,ffprobe=require_video_tools();p=read_json(base/'plan.json');identity=p['identity'];duration=identity['duration'];verbs,nouns=vocabulary(root,identity);rec=read_json(base/'recognition_cache.json')['records'];frames=read_json(base/'detection_cache.json')['frames'] if identity['detector']['mode']!='disabled' else [{'time':i,'hands':[],'objects':[]} for i in range(math.ceil(duration))]
    require(RULES['min_ratio']<=ratio<=RULES['max_ratio'],'Ratio must be 5–30%');require(shutil.disk_usage(dest.parent).free>=2*1024**3,'2 GiB reserve required')
    with old.lock(dest.with_suffix('.lock')):
        require(not dest.exists(),'Output exists');print('V400 motion analysis',flush=True);motion=motion_profile(decode_gray_samples(media,ffmpeg,max_samples=1201));rows=dense.dense_rows(rec,duration,motion);r0=read_json(base/'report.json');result=analyze(rows,frames,motion,duration,nouns,ratio,r0['plans']['reference_diverse_motion']['segments']);basehash={n:file_digest(base/n) for n in ('plan.json','receipt.json','recognition_cache.json','report.json')};
        if identity['detector']['mode']!='disabled':basehash['detection_cache.json']=file_digest(base/'detection_cache.json')
        plan={'release':'0.40.0','base_job':base_job,'source_sha256':identity['media_sha256'],'base_files':basehash,'ratio':ratio,'render_policies':list(policies),'rules':RULES,'implementation':file_digest(Path(__file__)),'automatic_promotion':False}
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            w=Path(td)/'job';w.mkdir();receipts={}
            for name in policies:
                print('V400 render',name,flush=True);receipts[name]=render(media,w/(name+'.mp4'),result['plans'][name]['segments'],duration,ratio,ffmpeg,ffprobe)
            report={'status':'CUSTOM_EXPERIMENT_NOT_ACCURACY_VALIDATED','duration':duration,'plan_sha256':canonical_sha(plan),'anchors':len(rows),'detector_enabled':identity['detector']['mode']!='disabled','reference_retained':True,'human_quality_validated':False,'limitations':['Camera translation only, not full stabilization; sampled frame geometry and box tracks are approximate.','Recognition scores uncalibrated, candidate changes and boundary shifts exploratory.','No human ratings or independent accuracy in this job.'],**result}
            write_report(w/'plan.json',plan);write_report(w/'report.json',report);write_report(w/'receipts.json',receipts);(w/'review.html').write_text(review_html(media,report,receipts,verbs,nouns),encoding='utf-8')
            require(file_digest(media)==plan['source_sha256'] and all(file_digest(base/n)==h for n,h in basehash.items()),'Source or base changed');manifest(w);w.rename(dest)
    return audit(root,media,job)

def manifest(w):
    (w/'SHA256SUMS.txt').write_text(''.join(f'{file_digest(p)}  {p.name}\n' for p in sorted(w.iterdir()) if p.name!='SHA256SUMS.txt'),encoding='utf-8')

def verify(w):
    expected={}
    for line in (w/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        h,n=line.split('  ',1);require(re.fullmatch(r'[A-Za-z0-9_.-]+',n) and n not in ('.','..','SHA256SUMS.txt') and n not in expected and re.fullmatch(r'[a-f0-9]{64}',h),'Invalid manifest');expected[n]=h
    require(expected and set(expected)=={p.name for p in w.iterdir() if p.name!='SHA256SUMS.txt'} and all((w/n).is_file() and not (w/n).is_symlink() and file_digest(w/n)==h for n,h in expected.items()),'Output manifest mismatch');return expected

def audit(root,media,job):
    w=job_path(root,'v400',job);verify(w);p=read_json(w/'plan.json');r=read_json(w/'report.json');receipts=read_json(w/'receipts.json');base=job_path(root,'v390',p['base_job']);require(p['implementation']==file_digest(Path(__file__)) and canonical_sha(p)==r['plan_sha256'] and file_digest(media)==p['source_sha256'] and all(file_digest(base/n)==h for n,h in p['base_files'].items()),'Lineage mismatch');old.audit_custom(root,p['base_job'],media);_,ffprobe=require_video_tools();d=r['duration'];ratio=p['ratio'];require(set(receipts)==set(p['render_policies']) and set(r['plans'])==set(POLICIES),'Policy mismatch')
    # Replay the complete decision pipeline from authenticated base caches and stored motion.
    identity=read_json(base/'plan.json')['identity'];_,nouns=vocabulary(root,identity);rec=read_json(base/'recognition_cache.json')['records'];frames=read_json(base/'detection_cache.json')['frames'] if identity['detector']['mode']!='disabled' else [{'time':i,'hands':[],'objects':[]} for i in range(math.ceil(d))];base_report=read_json(base/'report.json')
    rebuilt=analyze(dense.dense_rows(rec,d,r['motion']),frames,r['motion'],d,nouns,ratio,base_report['plans']['reference_diverse_motion']['segments'])
    require(all(canonical_sha(v)==canonical_sha(r[k]) for k,v in rebuilt.items()),'Decision replay mismatch')
    for name,s in r['plans'].items():
        m=metrics(cells_from(r['reference_rows'] if name=='reference' else r['rows'],'reference' if name=='reference' else 'candidate'),s['segments'],d,ratio);require(all(s[k]==v for k,v in m.items()),'Plan metric mismatch')
    for name,x in receipts.items():
        meta=probe_video(w/(name+'.mp4'),ffprobe);require(x['segments_sha256']==canonical_sha(r['plans'][name]['segments']) and x['source_sha256']==p['source_sha256'] and x['summary_sha256']==file_digest(w/(name+'.mp4')) and x['actual_seconds']==meta.get('duration_seconds') and 0<x['actual_seconds']<=d*ratio and x['summary_has_audio']==meta['has_audio'],'Render mismatch')
    return {'status':'V400_CUSTOM_INTEGRITY_PASS_NOT_ACCURACY_VALIDATED','job':job,'anchors':r['anchors'],'motion_accepted':r['motion_accepted'],'tracks':len(r['tracks']),'temporal_changes':len(r['changes']),'boundary_adjustments':len(r['boundary_adjustments']),'rendered':{k:v['actual_seconds'] for k,v in receipts.items()}}

def review_html(media,r,receipts,verbs,nouns):
    esc=html.escape;parts=['<!doctype html><meta charset="utf-8"><title>ActionLens v0.40</title><style>body{font:15px system-ui;max-width:1200px;margin:2rem auto;padding:1rem;background:#f7f8fa;color:#182435}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}video{width:100%;max-height:380px;background:#111}table{width:100%;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #ccc;text-align:left}button{cursor:pointer}</style><h1>ActionLens v0.40 • comparison</h1><p>Experimental predictions; scores are uncalibrated. Proximity is not contact.</p><h2>Original</h2><video controls id="source" src="'+esc(media.as_uri(),quote=True)+'"></video><h2>Rendered variants</h2><section>']
    for n in receipts:parts.append(f'<div><h3>{esc(n)}</h3><video controls src="{esc(n)}.mp4"></video></div>')
    parts.append('</section><h2>Plans</h2><table><tr><th>Policy</th><th>Seconds</th><th>Pairs</th><th>Runs</th><th>Confidence</th><th>Predicted events half-covered (policy timeline)</th></tr>')
    for n,s in r['plans'].items():parts.append(f'<tr><td>{esc(n)}</td><td>{s["selected_seconds"]:.2f}</td><td>{s["distinct_pairs"]}</td><td>{s["continuous_runs"]}</td><td>{s["mean_confidence"]:.3f}</td><td>{s["predicted_events_half_covered"]}</td></tr>')
    parts.append('</table><h2>Why clips were selected</h2>')
    for n,s in r['plans'].items():
        parts.append(f'<details><summary>{esc(n)}</summary>')
        for z in s['decisions']:parts.append(f'<p><button onclick="document.getElementById(\'source\').currentTime={z["start"]}">{z["start"]:.2f}–{z["end"]:.2f}s</button> score {z["score"]:.3f}: '+esc(', '.join(f'{k}={v:.3f}' for k,v in z['components'].items()))+'</p>')
        if not s['decisions']:parts.append('<p>Historical reference, unchanged.</p>')
        parts.append('</details>')
    parts.append('<h2>Refined timeline</h2><input placeholder="Filter actions" oninput="for(const r of document.querySelectorAll(\'tbody tr\'))r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase())"><table><thead><tr><th>Start</th><th>End</th><th>Action</th><th>Score</th></tr></thead><tbody>')
    for e in r['events']:parts.append(f'<tr><td><button onclick="document.getElementById(\'source\').currentTime={e["start"]}">{e["start"]:.2f}</button></td><td>{e["end"]:.2f}</td><td>{esc(old.label(e,verbs,nouns))}</td><td>{e["confidence"]:.3f}</td></tr>')
    return '\n'.join(parts+['</tbody></table>'])

def blind_pack(root,job,reviewer,seed):
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,40}',reviewer),'Invalid reviewer code');src=job_path(root,'v400',job);verify(src);p=read_json(src/'plan.json');names=list(p['render_policies']);require(len(names)>=2,'Render at least two variants');random.Random(seed).shuffle(names);dest=dense.pilot.safe_path(root.resolve(),Path('reports/v400/blind')/job/reviewer);require(not dest.exists(),'Review pack exists');dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        w=Path(td)/'pack';w.mkdir();public=w/'reviewer';public.mkdir();mapping={}
        for i,n in enumerate(names,1):
            code=f'clip_{i:02d}';shutil.copyfile(src/(n+'.mp4'),public/(code+'.mp4'));mapping[code]=n
        with (public/'ratings.csv').open('w',encoding='utf-8',newline='') as f:
            c=csv.writer(f);c.writerow(['reviewer_code','clip_code','relevance','completeness','coherence','low_redundancy','audio_continuity','notes']);c.writerows([[reviewer,k,'','','','','',''] for k in mapping])
        (public/'instructions.txt').write_text('Watch the original separately. Rate each anonymous clip 1–5 (higher is better) for each criterion; leave audio blank if not applicable. Do not inspect the private key. No ratings are prefilled.\n',encoding='utf-8');write_report(w/'PRIVATE_mapping.json',{'job':job,'seed':seed,'mapping':mapping,'source_sha256':p['source_sha256']});w.rename(dest)
    return str(dest)

def holdout_plan(root,files):
    """Freeze participant-disjoint candidate files; no official labels read or scored."""
    p=read_json(root/dense.third.PLAN);sp=read_json(root/dense.spatial.PLAN);require(canonical_sha(sp)==dense.stageb.FROZEN_V340 and canonical_sha(p)==sp['v320_plan_sha256'],'Training role lineage mismatch');excluded={v.split('_')[0] for v in p['all_roles']}|{'P01'};seen=set();items=[];_,ffprobe=require_video_tools()
    for path in sorted(map(Path,files)):
        m=re.fullmatch(r'(P\d+)_\d+',path.stem,re.I);require(m is not None and path.is_file(),'Require EPIC-named media');pid=m.group(1).upper();require(pid not in excluded and pid not in seen,'Participant previously used or duplicate');seen.add(pid);meta=probe_video(path,ffprobe);require(meta.get('probe_status')=='PROBED_UNVERIFIED','Invalid media');items.append({'video_id':path.stem.upper(),'participant':pid,'sha256':file_digest(path),'duration':meta['duration_seconds']})
    require(items,'No holdout candidates');out={'status':'HOLDOUT_CANDIDATES_FROZEN_NOT_OFFICIAL_SPLIT_VERIFIED','roles_sha256':canonical_sha(p),'excluded_participants':sorted(excluded),'candidates':items,'labels_read':False,'independent_test':False,'note':'Confirm official split and checkpoint training provenance before claiming independence.'};dest=root/'reports/v400/holdout_plan.json';require(not dest.exists(),'Holdout plan already frozen');write_report(dest,out);return out

def benchmark(root,mode):
    from .epic_actions import read_actions
    from .performance_v110 import _gt_alignment
    from .training_cohort_v160 import ANNOTATION_REL
    from .action_eval import detection_metrics,validate_predictions
    root=root.resolve();require(mode in ('run','audit'),'Invalid benchmark mode');ffmpeg,_=require_video_tools();target=dense.pilot.safe_path(root,Path('reports/v400/experiment'));target.parent.mkdir(parents=True,exist_ok=True)
    with dense.cache.acq.run_lock(root):
        entries,local,hashes,sp=det.verified_baseline(root);dp=read_json(root/det.R/'plan.json');require(canonical_sha(dp)==sem.V370_PLAN,'Detector plan mismatch');sem.verify_manifest(root/det.R/'experiment',sem.HASHES)
        vp=root/'datasets/epic_kitchens/annotations_source/EPIC_100_noun_classes.csv';require(file_digest(vp)==read_json(root/sem.PLAN)['vocab_sha256'],'Vocabulary mismatch');nouns=read_class_map(vp);require(set(nouns)==set(range(300)),'Incomplete nouns')
        plan={'release':'0.40.0','baseline':hashes,'detector_plan':sem.V370_PLAN,'vocab_sha256':file_digest(vp),'annotation_sha256':sp['annotation_sha256'],'implementation':file_digest(Path(__file__)),'rules':RULES,'ratio':.15,'cache_hashes':{},'ffmpeg':subprocess.check_output([ffmpeg,'-version'],text=True,timeout=30).splitlines()[0]};per={};details={};samples={'reference':[],'candidate':[]}
        for vid,e in sorted(entries.items()):
            media=dense.cache.acq.paths(root,e);cp=root/det.R/('detections_'+vid+'.json');plan['cache_hashes'][vid]=file_digest(cp);c=read_json(cp);require(c['identity']=={'plan_sha256':sem.V370_PLAN,'media_sha256':e['media_sha256']} and c['frames_sha256']==canonical_sha(c['frames']),'Detection cache mismatch');d=e['duration'];motion=motion_profile(decode_gray_samples(media,ffmpeg,max_samples=1201));result=analyze(local[vid]['rows'],c['frames'],motion,d,nouns,.15,local[vid]['summaries']['reference_diverse_motion']['segments']);gt=read_actions(root/ANNOTATION_REL,vid);require(gt,'Missing annotations');rec={k:[] for k in samples};corrected=introduced=0
            for r in result['rows']:
                g,_=_gt_alignment({'window_start':r['window'][0],'window_end':r['window'][1]},gt)
                if g is None:continue
                truth=(g.verb_class,g.noun_class);a=dense.pair(r['reference'])==truth;b=dense.pair(r['candidate'])==truth;corrected+=b and not a;introduced+=a and not b
                for k,y in [('reference',a),('candidate',b)]:rec[k].append((r[k]['confidence'],bool(y)))
            for k in samples:samples[k].extend(rec[k])
            scores={}
            for name,s in result['plans'].items():
                covered=[sum(sem.overlap(g.start,g.end,x['start'],x['end']) for x in s['segments']) for g in gt];scores[name]={k:v for k,v in s.items() if k not in ('segments','decisions')};scores[name].update(annotation_count=len(gt),annotations_half_covered=sum(x>=.5*(g.end-g.start) for x,g in zip(covered,gt)),annotation_duration_coverage=sum(covered)/sum(g.end-g.start for g in gt))
            maps={k:detection_metrics(gt,validate_predictions(result['reference_events' if k=='reference' else 'events'],video_id=vid,duration=d))['mean_map'] for k in samples}
            per[vid]={'motion_samples':len(motion),'motion_accepted':result['motion_accepted'],'tracks':len(result['tracks']),'changes':len(result['changes']),'boundary_adjustments':len(result['boundary_adjustments']),'eligible':len(rec['reference']),'correct':{k:sum(y for _,y in v) for k,v in rec.items()},'corrected':corrected,'introduced':introduced,'internal_map':maps,'reliability':{k:reliability(v) for k,v in rec.items()},'summaries':scores};details[vid]=result['plans'];require(file_digest(media)==e['media_sha256'],'Original changed');print('V400 benchmark',vid,flush=True)
        require(file_digest(root/ANNOTATION_REL)==plan['annotation_sha256'] and file_digest(vp)==plan['vocab_sha256'] and all(file_digest(root/det.R/('detections_'+v+'.json'))==h for v,h in plan['cache_hashes'].items()),'Inputs changed')
        report={'status':'TRAIN_V400_COMPLETE_NO_PROMOTION','plan_sha256':canonical_sha(plan),'per_video':per,'aggregate':{'eligible':len(samples['reference']),'correct':{k:sum(y for _,y in s) for k,s in samples.items()},'corrected':sum(v['corrected'] for v in per.values()),'introduced':sum(v['introduced'] for v in per.values()),'mean_video_internal_map':{k:sum(v['internal_map'][k] for v in per.values())/len(per) for k in samples},'reliability':{k:reliability(s) for k,s in samples.items()},'summary_comparison':sem.aggregate({k:v['summaries'] for k,v in per.items()})},'independent_test':False,'automatic_promotion':False,'weights_updated':False,'human_summary_f1':None,'limitations':['Previously inspected train cohort. Motion is bounded translation only; no true contact or calibrated score claims. Annotation overlap is not human summary quality.']}
        # Aggregate helper requires a few conventional fields.
        with tempfile.TemporaryDirectory(dir=target.parent) as td:
            w=Path(td)/'experiment';w.mkdir();write_report(w/'plan.json',plan);write_report(w/'report.json',report);write_report(w/'publication_aggregate.json',{k:v for k,v in report.items() if k!='per_video'});write_report(w/'local_summary_plans.json',details);manifest(w)
            if target.exists():require(verify(target)==verify(w),'Benchmark replay mismatch')
            else:require(mode=='run','Missing benchmark');w.rename(target)
        return report

def collect_ratings(pack):
    """Validate and decode manually completed blinded ratings; never fill missing scores."""
    pack=Path(pack);key=read_json(pack/'PRIVATE_mapping.json');mapping=key['mapping'];criteria=('relevance','completeness','coherence','low_redundancy','audio_continuity');rows=[];seen=set()
    with (pack/'reviewer/ratings.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            code=row['clip_code'];require(code in mapping and code not in seen and row['reviewer_code']==pack.name,'Unexpected or duplicate rating');seen.add(code);scores={}
            for c in criteria:
                val=row[c].strip();require(val in ('1','2','3','4','5') or (c=='audio_continuity' and not val),'Incomplete or invalid rating');scores[c]=int(val) if val else None
            rows.append({'clip_code':code,'policy':mapping[code],'scores':scores,'notes':row.get('notes','')})
    require(seen==set(mapping),'Missing ratings');out={'status':'HUMAN_RATINGS_COLLECTED_NOT_INDEPENDENT_STUDY','reviewer':pack.name,'job':key['job'],'ratings_sha256':file_digest(pack/'reviewer/ratings.csv'),'ratings':rows};dest=pack/'decoded_ratings.json';require(not dest.exists(),'Ratings already collected');write_report(dest,out);return out
