"""Local, label-free custom-video workflow and exploratory quality selector.
No promotion, training, downloads or benchmark labels in custom inference.
"""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import bisect, copy, html, json, math, os, re, shutil, subprocess, tempfile
import numpy as np
from . import semantic_summary_v380 as sem, interaction_timeline_v360 as dense
from . import interaction_detection_v370 as det, expanded_cache_v260 as cache
from . import temporal_context_v200 as context, adaptive_context_v210 as fusion
from .training_cohort_v160 import canonical_sha, file_digest, read_json, write_report, CHECKPOINT_REL, PINNED_MODEL_COMMIT
from .video_baseline import require_video_tools, decode_gray_samples
from .video_probe import probe_video
from .epic_actions import read_class_map

RULES={'ratio':.15,'confidence':.64,'novelty':.12,'completeness':.15,'motion':.04,'interaction':.02,'time':.03,'cut_penalty':.10,'confidence_floor':.35,'max_segments':80}
require=dense.require
BALANCED={'confidence':.50,'novelty':.24,'completeness':.10,'motion':.07,'interaction':.03,'time':.06,'cut_penalty':.10,'confidence_floor':.35}
POLICIES=('reference_diverse_motion','coherent_motion','quality_aware','quality_balanced')

def quality_optimize(cells,duration,balanced=False):
    """Greedy non-overlap selection, soft confidence floor, whole-event reward.
    Event completeness is based on predicted runs, not ground truth.
    """
    sem.validate_cells(cells,duration)
    pool=sem.candidates(cells,duration); ends=[c['end'] for c in cells]
    runs=[]
    for c in cells:
        k=dense.pair(c)
        if runs and runs[-1][2]==k:runs[-1]=(runs[-1][0],c['end'],k)
        else:runs.append((c['start'],c['end'],k))
    run_ends=[r[1] for r in runs]
    def complete(a,b):
        i=bisect.bisect_right(run_ends,a);mass=0.
        while i<len(runs) and runs[i][0]<b:
            x,y,_=runs[i];n=sem.overlap(a,b,x,y);mass+=n*(n/(y-x));i+=1
        return mass/(b-a)
    weights=BALANCED if balanced else RULES
    seen=Counter();quarters=Counter();selected=[];remaining=duration*.15
    def enrich(x):return (*x,complete(x[0],x[1]))
    pool=list(map(enrich,pool))
    def score(x):
        a,b,m,c,mo,it,whole=x;dt=b-a;q=min(3,int(4*(a+b)/2/duration))
        novelty=sum(v/(1+seen[k]/3)**.5 for k,v in m.items())/dt
        return weights['confidence']*c+weights['novelty']*novelty*(.5+.5*c if balanced else c)+weights['completeness']*whole+weights['motion']*mo+weights['interaction']*it+weights['time']/(1+quarters[q])**.5-weights['cut_penalty']/dt-max(0.,weights['confidence_floor']-c)*.4
    def add(x):
        nonlocal remaining
        a,b,m,c,mo,it,w=x;selected.append({'start':a,'end':b,'selection_score':round(score(x),8),'confidence':c,'predicted_event_completeness':w});seen.update(m);quarters[min(3,int(4*(a+b)/2/duration))]+=1;remaining-=b-a
    while remaining>=2.5-1e-8 and pool and len(selected)<79:
        feasible=[x for x in pool if x[1]-x[0]<=remaining+1e-8]
        if not feasible:break
        x=max(feasible,key=lambda x:(round(score(x),12),x[1]-x[0],-x[0]));add(x)
        pool=[p for p in pool if sem.overlap(x[0],x[1],p[0],p[1])<1e-8]
    if remaining>=1.-1e-8:
        ordered=sorted(selected,key=lambda s:s['start']);choices=[]
        for a,b in zip([0.]+[x['end'] for x in ordered],[x['start'] for x in ordered]+[duration]):
            length=min(remaining,b-a,10.)
            if length<1.-1e-8:continue
            for start in sorted({a,b-length,*[c['start'] for c in cells if a<=c['start']<=b-length]}):
                end=min(b,start+length);choices.append(enrich((start,end,*sem.describe(cells,start,end,ends))))
        if choices:add(max(choices,key=lambda x:(round(score(x),12),x[1]-x[0],-x[0])))
    selected.sort(key=lambda s:s['start']);require(selected,'No feasible summary clips')
    merged=[]
    for s in selected:
        if merged and abs(merged[-1]['end']-s['start'])<=1e-8:merged[-1]['end']=s['end']
        else:merged.append({'start':s['start'],'end':s['end']})
    return {'segments':merged,'decisions':selected,'target_seconds':duration*.15,**sem.structural(cells,merged,duration)}

def plans_for(local,detected,vocab):
    d=local['duration'];cells=sem.features(local,detected,'reference',vocab,'coherent_semantic')
    base=local['summaries']['reference_diverse_motion'];segments=base['segments']
    return {'reference_diverse_motion':{'segments':segments,'target_seconds':d*.15,**sem.structural(cells,segments,d)},'coherent_motion':sem.optimize(sem.features(local,detected,'reference',vocab,'coherent_motion'),d),'quality_aware':quality_optimize(cells,d),'quality_balanced':quality_optimize(cells,d,balanced=True)}

@contextmanager
def lock(path):
    try:f=path.open('x',encoding='utf-8')
    except FileExistsError:raise ValueError('Job lock exists; check that no process is running before removing it')
    try:
        with f:f.write(str(os.getpid()))
        yield
    finally:path.unlink(missing_ok=True)

def native_assets(root,device):
    import torch
    from run_epic_tsm_v080 import model_origin
    ckpt=root/CHECKPOINT_REL;repo=root/'tools/epic100_official_action_models'
    require(file_digest(ckpt)==cache.EXPECTED_CHECKPOINT,'Unexpected TSM checkpoint')
    require(model_origin(repo)['commit']==PINNED_MODEL_COMMIT,'Unexpected TSM revision')
    require(subprocess.run(['git','-C',str(repo),'diff','HEAD','--quiet'],timeout=30).returncode==0,'Tracked model source changed')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
    require(device!='cuda' or torch.cuda.is_available(),'CUDA unavailable')
    vocabpaths=[root/'datasets/epic_kitchens/annotations_source'/f'EPIC_100_{x}_classes.csv' for x in ('verb','noun')]
    verbs,nouns=map(read_class_map,vocabpaths);require(set(verbs)==set(range(97)) and set(nouns)==set(range(300)),'Incomplete class lists')
    return ckpt,repo,device,verbs,nouns,{'checkpoint_sha256':file_digest(ckpt),'model_commit':PINNED_MODEL_COMMIT,'device':device,'torch':str(torch.__version__),'class_hashes':[file_digest(p) for p in vocabpaths]}

def native_predict(ckpt,repo,device,media,meta,ffmpeg):
    import torch
    from .epic_tsm_v080 import safe_checkpoint,load_official_tsm,decode_eight_frames,normalize_rgb_frames
    net,_=load_official_tsm(repo,safe_checkpoint(ckpt),device=device)
    def predict(a,b):
        frames=decode_eight_frames(media,a,b,width=meta['width'],height=meta['height'],ffmpeg=ffmpeg)
        with torch.inference_mode():x=net(normalize_rgb_frames(frames,torch).to(device)).reshape(-1)
        require(x.numel()==397 and torch.isfinite(x).all(),'Invalid TSM logits')
        return torch.cat((torch.softmax(x[:97],0),torch.softmax(x[97:],0))).cpu().tolist()
    return predict

def records_for(job,identity,duration,predict):
    path=job/'recognition_cache.json';grid=cache.grid(duration,1.);rows=[]
    if path.exists():
        r=read_json(path);rows=r['records'];require(r['identity']==identity and r['records_sha256']==canonical_sha(rows) and len(rows)<=len(grid),'Cache mismatch')
        for row,interval in zip(rows,grid):
            require(row['interval']==list(interval),'Cache grid mismatch');fusion.probabilities(row['probabilities'])
    for i,(a,b) in enumerate(grid[len(rows):],len(rows)+1):
        clips=[(a,b),context.centered_clip(a,b,2.),context.centered_clip(a,b,1.)];memo={}
        for x in clips:
            if x not in memo:memo[x]=predict(*x)
        ps=[memo[x] for x in clips];fusion.probabilities(ps);rows.append({'interval':[a,b],'probabilities':ps})
        if i%25==0 or i==len(grid):
            write_report(path,{'identity':identity,'records':rows,'records_sha256':canonical_sha(rows)});print(f'V390 recognition {i}/{len(grid)}',flush=True)
    return rows

def detection_assets(root,enabled):
    if not enabled:return {'mode':'disabled'}
    plan=read_json(root/det.R/'plan.json');require(canonical_sha(plan)==sem.V370_PLAN,'Verified v370 detector plan required')
    exe=root/det.ENV;assets=[root/det.ASSETS/n for n in det.NAMES];worker=root/'scripts/detector_worker_v370.py'
    require(exe.is_file() and all(file_digest(p)==plan['models'][n] for p,n in zip(assets,det.NAMES)) and file_digest(worker)==plan['worker'],'Detector assets changed')
    env=sorted(subprocess.check_output([str(exe),'-m','pip','freeze','--all'],text=True,timeout=60).splitlines());require(env==plan['environment'],'Detector environment changed')
    return {'mode':'mediapipe','models':plan['models'],'worker':plan['worker'],'environment':env}

def detection_frames(root,job,media,duration,ffmpeg,identity):
    path=job/'detection_cache.json'
    if path.exists():
        r=read_json(path);require(r['identity']==identity and r['frames_sha256']==canonical_sha(r['frames']),'Detection cache mismatch');return det.validate_frames(r['frames'],duration)
    if identity['detector']['mode']=='disabled':return [{'time':i,'hands':[],'objects':[]} for i in range(math.ceil(duration))]
    assets=[root/det.ASSETS/n for n in det.NAMES]
    with tempfile.TemporaryDirectory(dir=job) as td:
        out=Path(td)/'frames.json';subprocess.run([str(root/det.ENV),str(root/'scripts/detector_worker_v370.py'),'--media',str(media),'--hand',str(assets[0]),'--object',str(assets[1]),'--duration',str(duration),'--ffmpeg',ffmpeg,'--output',str(out)],check=True,timeout=7200)
        frames=det.validate_frames(json.loads(out.read_text(encoding="utf-8")),duration)
        write_report(path,{'identity':identity,'frames':frames,'frames_sha256':canonical_sha(frames)});return frames

def label(p,verbs,nouns):return verbs[p['verb_class']]['key']+' / '+nouns[p['noun_class']]['key']

def review_html(media,report,verbs,nouns):
    esc=html.escape;events=report['events'];plans=report['plans'];selected=report['rendered_policy'];lines=['<!doctype html><meta charset=utf-8><title>ActionLens custom video</title><style>body{font:15px system-ui;max-width:1200px;margin:2em auto;padding:1em}video{width:100%;max-height:400px}section{display:grid;grid-template-columns:1fr 1fr;gap:20px}td,th{padding:6px;border-bottom:1px solid #ddd;text-align:left}button{cursor:pointer}table{width:100%}</style><h1>ActionLens • Local video review</h1><p>Predicted labels and approximate boundaries; no human validation.</p><section><div><h2>Original</h2><video controls id="src" src="'+esc(media.as_uri(),quote=True)+'"></video></div><div><h2>Summary: '+esc(selected)+'</h2><video controls src="summary.mp4"></video></div></section><h2>Policy comparison</h2><table><tr><th>Policy</th><th>Seconds</th><th>Predicted pairs</th><th>Runs</th><th>Mean confidence</th></tr>']
    for n,p in plans.items():lines.append(f'<tr><td>{esc(n)}</td><td>{p["selected_seconds"]:.2f}</td><td>{p["distinct_pairs"]}</td><td>{p["continuous_runs"]}</td><td>{p["mean_confidence"]:.3f}</td></tr>')
    lines.append('</table><h2>Selected source intervals</h2>')
    for s in plans[selected]['segments']:lines.append(f'<button onclick="document.getElementById(\'src\').currentTime={s["start"]:.6f}">{s["start"]:.2f}–{s["end"]:.2f}s</button> ')
    lines.append('<h2>Predicted action timeline</h2><input id="filter" placeholder="Filter action labels" oninput="for(const r of document.querySelectorAll(\'tbody tr\'))r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase())"><table><thead><tr><th>Start</th><th>End</th><th>Action</th><th>Confidence</th></tr></thead><tbody>')
    for e in events:lines.append(f'<tr><td><button onclick="document.getElementById(\'src\').currentTime={e["start"]:.6f}">{e["start"]:.2f}</button></td><td>{e["end"]:.2f}</td><td>{esc(label(e,verbs,nouns))}</td><td>{e["confidence"]:.3f}</td></tr>')
    return '\n'.join(lines+['</tbody></table>'])

def assemble(local,frames,verbs,nouns):
    features,episodes=det.evidence(frames,local['duration']);detected={'duration':local['duration'],'media_sha256':local['media_sha256'],'features':features,'episodes':episodes}
    return plans_for(local,detected,nouns),episodes

def run_custom(root,media,job_id,device='auto',with_detector=True,policy='reference_diverse_motion'):
    root=root.resolve();media=media.resolve();require(media.is_file() and media.suffix.lower() in ('.mp4','.mov','.mkv'),'Select a local MP4, MOV or MKV');require(re.fullmatch(r'[A-Za-z0-9_-]{1,48}',job_id) and policy in POLICIES,'Invalid job name or policy')
    ffmpeg,ffprobe=require_video_tools();meta=probe_video(media,ffprobe);require(meta['probe_status']=='PROBED_UNVERIFIED' and 10<=meta['duration_seconds']<=1200 and meta['width']>0 and meta['height']>0 and meta['video_stream_count']==1,'Require one video stream, 10–1200 seconds');duration=meta['duration_seconds']
    ckpt,repo,device,verbs,nouns,model=native_assets(root,device);detector=detection_assets(root,with_detector);digest=file_digest(media)
    identity={'release':'0.39.0','media_sha256':digest,'duration':duration,'model':model,'detector':detector,'implementation':file_digest(Path(__file__)),'ffmpeg':subprocess.check_output([ffmpeg,'-version'],text=True,timeout=30).splitlines()[0],'numpy':np.__version__}
    job=dense.pilot.safe_path(root,Path('outputs/v390')/job_id);job.mkdir(parents=True,exist_ok=True)
    with lock(job/'job.lock'):
        pp=job/'plan.json';plan={'identity':identity,'policy':policy,'rules':RULES,'balanced_rules':BALANCED}
        if pp.exists():require(read_json(pp)==plan,'Job identity or policy changed; choose a new job ID')
        else:write_report(pp,plan)
        require(not (job/'receipt.json').exists() and not (job/'summary.mp4').exists(),'Completed or rendered job exists; choose a new job ID')
        require(shutil.disk_usage(job).free>=2*1024**3,'2 GiB free required')
        # Lazy model load only if a cache miss occurs.
        predict=None
        def lazy(a,b):
            nonlocal predict
            if predict is None:predict=native_predict(ckpt,repo,device,media,meta,ffmpeg)
            return predict(a,b)
        records=records_for(job,identity,duration,lazy)
        motion=dense.motion_profile(decode_gray_samples(media,ffmpeg,max_samples=1201));rows=dense.dense_rows(records,duration,motion);events=dense.events(rows,'reference')
        local={'duration':duration,'media_sha256':digest,'rows':rows,'summaries':{'reference_diverse_motion':dense.select_summary(events,duration,'diverse_motion')}}
        frames=detection_frames(root,job,media,duration,ffmpeg,identity);plans,episodes=assemble(local,frames,verbs,nouns)
        require(file_digest(media)==digest and file_digest(ckpt)==model['checkpoint_sha256'] and detection_assets(root,with_detector)==detector,'Source or model changed')
        report={'status':'CUSTOM_VIDEO_PREDICTED_NOT_BENCHMARKED','plan_sha256':canonical_sha(plan),'source_sha256':digest,'duration':duration,'anchors':len(rows),'events':events,'episodes':episodes,'plans':plans,'rendered_policy':policy,'detector_enabled':with_detector,'labels_scored':False,'limitations':['Uncalibrated EPIC kitchen labels; non-kitchen videos may be poorly recognized.','Boundaries approximate; proximity is not contact.','No camera compensation or human quality validation.']}
        # Only publish result artifacts together after successful rendering.
        with tempfile.TemporaryDirectory(dir=job) as td:
            stage=Path(td);receipt=sem.render_strict(media,stage/'summary.mp4',plans[policy]['segments'],duration,ffmpeg,ffprobe);receipt.update(plan_sha256=canonical_sha(plan),policy=policy,segments_sha256=canonical_sha(plans[policy]['segments']))
            require(receipt['source_sha256']==digest,'Source changed before render');write_report(stage/'report.json',report);(stage/'review.html').write_text(review_html(media,report,verbs,nouns),encoding='utf-8');receipt['report_sha256']=file_digest(stage/'report.json');receipt['review_sha256']=file_digest(stage/'review.html');write_report(stage/'receipt.json',receipt)
            for name in ('report.json','review.html','summary.mp4','receipt.json'): (stage/name).rename(job/name)
        print('V390_CUSTOM_COMPLETE',job,flush=True);return receipt

def audit_custom(root,job_id,media):
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,48}',job_id),'Invalid job name')
    job=dense.pilot.safe_path(root.resolve(),Path('outputs/v390')/job_id);receipt=read_json(job/'receipt.json');plan=read_json(job/'plan.json');report=read_json(job/'report.json');policy=report['rendered_policy'];d=report['duration'];segments=report['plans'][policy]['segments'];_,ffprobe=require_video_tools()
    require(receipt['plan_sha256']==report['plan_sha256']==canonical_sha(plan) and receipt['policy']==policy==plan['policy'],'Plan mismatch')
    require(receipt['report_sha256']==file_digest(job/'report.json') and receipt['review_sha256']==file_digest(job/'review.html') and receipt['summary_sha256']==file_digest(job/'summary.mp4'),'Output fingerprint mismatch')
    require(receipt['source_sha256']==report['source_sha256']==plan['identity']['media_sha256']==file_digest(media),'Source fingerprint mismatch')
    require(receipt['segments_sha256']==canonical_sha(segments) and all(0<=s['start']<s['end']<=d for s in segments) and all(a['end']<=b['start'] for a,b in zip(segments,segments[1:])) and sum(s['end']-s['start'] for s in segments)<=.15*d+1e-7,'Invalid selected segments')
    meta=probe_video(job/'summary.mp4',ffprobe);original=probe_video(media,ffprobe);require(meta['probe_status']==original['probe_status']=='PROBED_UNVERIFIED' and original['duration_seconds']==d and 0<meta['duration_seconds']<=d*.15 and meta['duration_seconds']==receipt['actual_seconds'] and meta['has_audio']==original['has_audio']==receipt['summary_has_audio'],'Rendered media audit failed')
    # Revalidate cache identity, content digest and full coverage without model inference.
    r=read_json(job/'recognition_cache.json');require(r['identity']==plan['identity'] and r['records_sha256']==canonical_sha(r['records']) and len(r['records'])==len(cache.grid(d,1.)),'Recognition cache mismatch')
    for row,interval in zip(r['records'],cache.grid(d,1.)):
        require(row['interval']==list(interval),'Cache grid mismatch');fusion.probabilities(row['probabilities'])
    if plan['identity']['detector']['mode']!='disabled':
        r=read_json(job/'detection_cache.json');require(r['identity']==plan['identity'] and r['frames_sha256']==canonical_sha(r['frames']),'Detection cache mismatch');det.validate_frames(r['frames'],d)
    return {'status':'V390_CUSTOM_INTEGRITY_PASS_NOT_ACCURACY_VALIDATED','anchors':report['anchors'],'summary_seconds':meta['duration_seconds'],'summary_has_audio':meta['has_audio'],'policy':policy}

V380_PLAN='5781e327a11bcb6ebcc71a970863619828f3b9102c96e7e25f5062d508ec9a00'
V380_HASHES={'human_review_template.csv':'e01d16bd942d15198fb227e0fefd9c99f56e3c3f158326717b14339b795105a2','local_summary_plans.json':'113844d251ff099239049f9682e8d7cdb34f3a37550bad4040aaaf4b06ccc11f','publication_aggregate.json':'049b6f9e33a73492f56b28a974d3ba40f7073cfabf9ab338bd233c7ab3e485c5','report.json':'f8bcafb63dca026a8baab3afcb797ee979e5bb1e931c944056aac8def376d198','review.html':'1559e8c832f825747c3a618c71b0492d680ec6e34a0bd2657a4970133c89745d'}

def benchmark(root,mode):
    """Re-score fixed training cohort only, never choose a policy using labels."""
    from .epic_actions import read_actions
    from .training_cohort_v160 import ANNOTATION_REL
    require(mode in ('benchmark','benchmark-audit'),'Invalid mode');root=root.resolve()
    with dense.cache.acq.run_lock(root):
        entries,local,_,sp=det.verified_baseline(root);p37=root/det.R/'experiment';sem.verify_manifest(p37,sem.HASHES);require(canonical_sha(read_json(root/det.R/'plan.json'))==sem.V370_PLAN,'v370 plan mismatch');detections=read_json(p37/'local_interactions.json');sem.verify_manifest(root/sem.OUT,V380_HASHES);require(canonical_sha(read_json(root/sem.PLAN))==V380_PLAN,'v380 plan mismatch')
        vocabpath=root/'datasets/epic_kitchens/annotations_source/EPIC_100_noun_classes.csv';vocab=read_class_map(vocabpath);require(set(vocab)==set(range(300)),'Incomplete noun vocabulary');require(file_digest(vocabpath)==read_json(root/sem.PLAN)['vocab_sha256'],'Changed vocabulary')
        p={'v380_plan':V380_PLAN,'v380_reports':V380_HASHES,'v360_reports':det.BASE_HASHES,'v370_reports':sem.HASHES,'implementation':file_digest(Path(__file__)),'rules':RULES,'balanced_rules':BALANCED,'vocab_sha256':file_digest(vocabpath),'annotation_sha256':sp['annotation_sha256']};allplans={};per={}
        for vid in sorted(entries):
            require(local[vid]['media_sha256']==detections[vid]['media_sha256']==entries[vid]['media_sha256'],'Source mismatch');plans=plans_for(local[vid],detections[vid],vocab);allplans[vid]=plans
            gt=read_actions(root/ANNOTATION_REL,vid);require(gt and all(g.video_id==vid for g in gt),'Invalid labels');metrics={}
            for n,s in plans.items():
                covered=[sum(sem.overlap(g.start,g.end,x['start'],x['end']) for x in s['segments']) for g in gt];metrics[n]={k:v for k,v in s.items() if k not in ('segments','decisions')};metrics[n].update(annotation_count=len(gt),annotations_half_covered=sum(c>=.5*(g.end-g.start) for c,g in zip(covered,gt)),annotation_duration_coverage=sum(covered)/sum(g.end-g.start for g in gt))
            per[vid]=metrics;print('V390 benchmark',vid,flush=True)
        require(file_digest(root/ANNOTATION_REL)==p['annotation_sha256'] and file_digest(vocabpath)==p['vocab_sha256'],'Evaluation inputs changed')
        report={'status':'TRAIN_QUALITY_SUMMARY_COMPLETE_NO_PROMOTION','aggregate':sem.aggregate(per),'per_video':per,'plan_sha256':canonical_sha(p),'independent_test':False,'weights_updated':False,'automatic_promotion':False,'human_summary_f1':None,'limitations':['Previously inspected train cohort. Annotation overlap is not human summary agreement.','Quality weights fixed by developer, not learned; predicted completeness is not ground truth.']}
        base=dense.pilot.safe_path(root,Path('reports/v390'));base.mkdir(parents=True,exist_ok=True);target=base/'experiment'
        with tempfile.TemporaryDirectory(dir=base) as td:
            w=Path(td)/'experiment';w.mkdir();write_report(w/'plan.json',p);write_report(w/'report.json',report);write_report(w/'publication_aggregate.json',{k:v for k,v in report.items() if k!='per_video'});write_report(w/'local_summary_plans.json',allplans)
            (w/'SHA256SUMS.txt').write_text(''.join(f'{file_digest(f)}  {f.name}\n' for f in sorted(w.iterdir())),encoding='utf-8')
            if target.exists():require({f.name:file_digest(f) for f in target.iterdir()}=={f.name:file_digest(f) for f in w.iterdir()},'Existing experiment differs')
            else:require(mode=='benchmark','Missing benchmark');w.rename(target)
        return report
