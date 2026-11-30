"""Additive v0.41: task proxies, cross-participant calibration and editable summaries.
No automatic promotion, no trained detector or official independent benchmark claim.
"""
from pathlib import Path
from collections import Counter
import bisect, csv, html, json, math, tempfile, shutil, re
from . import intelligence_v400 as prev, semantic_summary_v380 as sem, interaction_timeline_v360 as dense
from .training_cohort_v160 import canonical_sha, file_digest, read_json, write_report
require=prev.require
POLICIES=('reference','event_coverage','task_aware')
# Conservative hand-authored kitchen categories; no substring guessing.
GROUPS={'beverage':('coffee','tea','water','kettle','maker coffee','coffee maker','filter','cup','mug'),
'food_preparation':('bread','toast','toaster','knife','board','vegetable','onion','tomato','carrot','egg','butter','cheese'),
'cooking':('pan','pot','hob','stove','oven','microwave'),
'cleaning':('sink','sponge','soap','cloth','dishwasher','brush'),
'storage':('fridge','refrigerator','cupboard','drawer','container','lid','bag','bottle')}
LOOKUP={x:g for g,xx in GROUPS.items() for x in xx}

def noun_group(n,nouns):
    key=sem.label(nouns.get(n,{}).get('key',''))
    return LOOKUP.get(key,'other')

def calibration_bins(record):
    bins=record['bins'];require(len(bins)==10,'Expected ten bins');out=[]
    for i,b in enumerate(bins):
        n=b['count'];a=b['accuracy'];m=b['mean_score'];require(isinstance(n,int) and n>=0 and abs(b['lower']-i/10)<1e-9 and abs(b['upper']-(i+1)/10)<1e-9,'Invalid bin')
        if n:
            require(a is not None and m is not None and 0<=a<=1 and i/10-1e-9<=m<=(i+1)/10+1e-9 and abs(a*n-round(a*n))<1e-6,'Invalid bin statistics')
        else:require(a is None and m is None,'Empty bin has values')
        out.append((n,round(a*n) if n else 0,m if n else 0.))
    require(sum(x[0] for x in out)==record['count'] and record['count']>0,'Bin count mismatch');return out

def fit_bins(records):
    """Monotone piecewise-constant bin calibration with Laplace smoothing; PAVA."""
    data=[calibration_bins(r) for r in records];require(data,'No calibration training records')
    blocks=[]
    for i in range(10):
        n=sum(x[i][0] for x in data);y=sum(x[i][1] for x in data)
        blocks.append([i,i,n+2,y+1])
        while len(blocks)>1 and blocks[-2][3]/blocks[-2][2]>blocks[-1][3]/blocks[-1][2]:
            b=blocks.pop();a=blocks.pop();blocks.append([a[0],b[1],a[2]+b[2],a[3]+b[3]])
    values=[0.]*10
    for a,b,n,y in blocks:
        for i in range(a,b+1):values[i]=y/n
    return values

def score_bins(record,values):
    require(len(values)==10 and all(math.isfinite(x) and 0<=x<=1 for x in values),'Invalid calibration mapping')
    data=calibration_bins(record);n=record['count'];groups={}
    for (count,yes,_),p in zip(data,values):
        i=min(9,int(p*10));a=groups.setdefault(i,[0,0,0.]);a[0]+=count;a[1]+=yes;a[2]+=count*p
    return {'count':n,'brier':sum(y*(1-p)**2+(c-y)*p*p for (c,y,_),p in zip(data,values))/n,'ece':sum(abs(p-y) for c,y,p in groups.values())/n}

def crossfit(report):
    """Hold out all videos of a participant together; no use of held-out labels in fit."""
    require(report['status']=='TRAIN_V400_COMPLETE_NO_PROMOTION' and not report['independent_test'],'Expected v400 training report')
    per=report['per_video'];participants=sorted({v.split('_')[0] for v in per});require(len(participants)>=3,'At least three participants required');results={}
    for policy in ('reference','candidate'):
        folds=[]
        for pid in participants:
            train=[r['reliability'][policy] for v,r in per.items() if v.split('_')[0]!=pid];test=[r['reliability'][policy] for v,r in per.items() if v.split('_')[0]==pid];values=fit_bins(train)
            scores=[score_bins(r,values) for r in test];n=sum(r['count'] for r in test)
            folds.append({'participant':pid,'count':n,'mapping':values,'raw_brier':sum(r['brier']*r['count'] for r in test)/n,'calibrated_brier':sum(r['brier']*r['count'] for r in scores)/n,'raw_ece':sum(r['ece']*r['count'] for r in test)/n,'calibrated_ece':sum(r['ece']*r['count'] for r in scores)/n})
        n=sum(f['count'] for f in folds);results[policy]={'folds':folds,'count':n,**{k:sum(f[k]*f['count'] for f in folds)/n for k in ('raw_brier','calibrated_brier','raw_ece','calibrated_ece')}}
    return {'status':'TRAIN_PARTICIPANT_DISJOINT_BIN_CALIBRATION_NOT_INDEPENDENT','source_plan_sha256':report['plan_sha256'],'policies':results,'automatic_promotion':False,'limitations':['Same previously inspected cohort; participant-held-out fitting only.','ECE is a sample-weighted mean of per-video ECE values, not pooled ECE.','Calibration is top-label correctness, not a calibrated multiclass distribution. No deployment.']}

def activities(cells,duration,nouns,verbs):
    """Chronological task proxies from predicted noun groups, not inferred ground truth tasks."""
    sem.validate_cells(cells,duration);out=[]
    for c in cells:
        group=noun_group(c['noun_class'],nouns);dt=c['end']-c['start'];p=dense.pair(c)
        if out and out[-1]['group']==group and c['end']-out[-1]['start']<=45:
            x=out[-1];x['end']=c['end'];x['mass'][p]+=dt;x['confidence_mass']+=dt*c['confidence']
        else:out.append({'start':c['start'],'end':c['end'],'group':group,'mass':Counter({p:dt}),'confidence_mass':dt*c['confidence']})
    for i,x in enumerate(out):
        p=x['mass'].most_common(1)[0][0];x['id']=i;x['mean_score']=x.pop('confidence_mass')/(x['end']-x['start']);x['dominant_action']=f"{verbs.get(p[0],{}).get('key',str(p[0]))} / {nouns.get(p[1],{}).get('key',str(p[1]))}";x['distinct_pairs']=len(x.pop('mass'))
    return out

def task_summary(cells,duration,ratio,nouns,verbs):
    """Deterministic task coverage + confidence + action novelty, no annotation input."""
    sem.validate_cells(cells,duration);require(.05<=ratio<=.30,'Ratio must be 5–30%');chapters=activities(cells,duration,nouns,verbs);ends=[c['end'] for c in cells];ce=[c['end'] for c in chapters];seen=Counter();seen_group=Counter();seen_chapter=Counter();selected=[];remaining=duration*ratio
    def make(a,b):
        m,conf,mot,it=sem.describe(cells,a,b,ends);groups=Counter();ch=Counter();i=bisect.bisect_right(ce,a)
        while i<len(chapters) and chapters[i]['start']<b:
            x=chapters[i];d=sem.overlap(a,b,x['start'],x['end']);ch[i]+=d;groups[x['group']]+=d;i+=1
        return a,b,m,conf,mot,it,groups,ch
    pool=[make(a,b) for a,b,*_ in sem.candidates(cells,duration)]
    def value(x):
        a,b,m,c,mo,it,g,ch=x;dt=b-a;nov=sum(v/(1+seen[k]/3)**.5 for k,v in m.items())/dt;gn=sum(v/(1+seen_group[k]/6)**.5 for k,v in g.items())/dt;coverage=sum(v/(1+seen_chapter[k]/3)**.5 for k,v in ch.items())/dt;whole=sum(v*v/(chapters[k]['end']-chapters[k]['start']) for k,v in ch.items())/dt
        parts={'confidence':c,'action_novelty':nov,'task_novelty':gn,'chapter_coverage':coverage,'chapter_completeness':whole,'motion':mo,'interaction':it,'cut_cost':-1/dt}
        score=.43*c+.17*nov+.12*gn+.11*coverage+.12*whole+.03*mo+.02*it-.10/dt-.25*max(0.,.3-c);return score,parts
    def add(x):
        nonlocal remaining
        a,b,m,_,_,_,g,ch=x;s,parts=value(x);selected.append({'start':a,'end':b,'score':s,'components':parts});remaining-=b-a;seen.update(m);seen_group.update(g);seen_chapter.update(ch)
    while remaining>=2.5-1e-8 and len(selected)<119:
        feasible=[x for x in pool if x[1]-x[0]<=remaining+1e-8]
        if not feasible:break
        x=max(feasible,key=lambda x:(round(value(x)[0],12),x[1]-x[0],-x[0]));add(x);pool=[p for p in pool if sem.overlap(x[0],x[1],p[0],p[1])<1e-8]
    if remaining>=.5 and len(selected)<120:
        ordered=sorted(selected,key=lambda x:x['start']);choices=[]
        for a,b in zip([0.]+[x['end'] for x in ordered],[x['start'] for x in ordered]+[duration]):
            length=min(remaining,b-a,10.)
            if length<.5:continue
            for start in sorted({a,b-length,*[c['start'] for c in cells if a<=c['start']<=b-length]}):choices.append(make(start,min(b,start+length)))
        if choices:add(max(choices,key=lambda x:(round(value(x)[0],12),-x[0])))
    require(selected,'No feasible summary');segments=[]
    for s in sorted(selected,key=lambda x:x['start']):
        if segments and abs(segments[-1]['end']-s['start'])<1e-8:segments[-1]['end']=s['end']
        else:segments.append({'start':s['start'],'end':s['end']})
    return {'segments':segments,'decisions':selected,**prev.metrics(cells,segments,duration,ratio),'task_groups_selected':sorted(seen_group),'chapters_touched':len(seen_chapter)}

def intervals(items,duration):
    require(isinstance(items,list) and 0<len(items)<=10000 and math.isfinite(duration) and duration>0,'Invalid intervals')
    out=[]
    for x in items:
        require(isinstance(x,dict) and set(x)=={'start','end'} and all(type(x[k]) in (float,int) and math.isfinite(x[k]) for k in x),'Invalid interval values');a,b=float(x['start']),float(x['end']);require(0<=a<b<=duration,'Interval outside source');out.append({'start':a,'end':b})
    return sorted(out,key=lambda x:x['start'])

def validate_edit(items,duration,ratio):
    require(.05<=ratio<=.30,'Invalid ratio');out=intervals(items,duration);require(len(out)<=120 and all(a['end']<=b['start'] for a,b in zip(out,out[1:])),'Overlapping intervals or too many clips');require(sum(x['end']-x['start'] for x in out)<=duration*ratio+1e-7,'Edited duration exceeds budget');return out

def union(items,duration):
    out=[]
    for x in intervals(items,duration):
        if out and x['start']<=out[-1]['end']:out[-1]['end']=max(out[-1]['end'],x['end'])
        else:out.append(x.copy())
    return out

def interval_f1(pred,truth,duration):
    p=union(pred,duration);g=union(truth,duration);a=sum(x['end']-x['start'] for x in p);b=sum(x['end']-x['start'] for x in g);i=sum(sem.overlap(x['start'],x['end'],y['start'],y['end']) for x in p for y in g);return {'precision':i/a,'recall':i/b,'f1':2*i/(a+b),'intersection_seconds':i}

def human_overlap(spec):
    """Explicit human intervals; generic temporal overlap, NOT official FPVSum protocol."""
    require(spec.get('schema')=='actionlens-human-intervals-v1' and isinstance(spec.get('reviewers'),dict) and spec['reviewers'],'Invalid evaluation schema');d=spec['duration'];p=spec['prediction'];scores={k:interval_f1(p,g,d) for k,g in sorted(spec['reviewers'].items())};return {'status':'USER_SUPPLIED_HUMAN_INTERVAL_OVERLAP_NOT_OFFICIAL_BENCHMARK','reviewers':scores,'macro_f1':sum(x['f1'] for x in scores.values())/len(scores),'independent_test':False}

def analyze(report,nouns,verbs,ratio):
    d=report['duration'];base=prev.cells_from(report['reference_rows'],'reference');cells=prev.cells_from(report['rows']);plans={}
    for n in ('reference','event_coverage'):
        c=base if n=='reference' else cells
        if abs(ratio-report['plans'][n]['target_seconds']/d)<1e-10:plans[n]=report['plans'][n]
        else:plans[n]=prev.optimize(c,d,ratio,n)
    plans['task_aware']=task_summary(cells,d,ratio,nouns,verbs)
    # Compare all plans on one fixed reference timeline, not different denominators.
    common={n:prev.metrics(base,p['segments'],d,ratio) for n,p in plans.items()}
    return {'duration':d,'ratio':ratio,'activities':activities(cells,d,nouns,verbs),'plans':plans,'common_reference_metrics':common,'observations':report['observations'],'tracks':report['tracks'],'automatic_promotion':False,'human_quality_validated':False,'limitations':['Task groups are predicted noun proxies, not validated tasks.','Box labels are existing general-purpose detector outputs; no domain detector training or true contact claim.','Scores uncalibrated in custom jobs; no independent quality validation.']}

def review(media,r,receipts,plan,hands):
    """Offline review: edit JSON locally, source-time seek, sampled tracking overlays."""
    esc=html.escape;payload=json.dumps({'duration':r['duration'],'ratio':r['ratio'],'plans':{k:v['segments'] for k,v in r['plans'].items()},'observations':r['observations'],'hands':hands,'plan_sha256':canonical_sha(plan)},ensure_ascii=True).replace('<','\\u003c')
    rows=''.join(f'<tr><td><button onclick="seek({x["start"]})">{x["start"]:.2f}</button></td><td>{x["end"]:.2f}</td><td>{esc(x["group"])}</td><td>{esc(x["dominant_action"])}</td><td>{x["mean_score"]:.3f}</td></tr>' for x in r['activities'])
    videos=''.join(f'<article><h3>{esc(n)}</h3><video controls preload="metadata" src="{esc(n)}.mp4"></video></article>' for n in receipts)
    metrics=''.join(f'<tr><td>{esc(n)}</td><td>{x["selected_seconds"]:.2f}</td><td>{x["distinct_pairs"]}</td><td>{x["continuous_runs"]}</td><td>{x["mean_confidence"]:.3f}</td><td>{x["predicted_events_half_covered"]}</td></tr>' for n,x in r['common_reference_metrics'].items())
    return '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ActionLens v0.41 Activity Review</title><style>body{font:15px system-ui;background:#f6f8fb;color:#182435;max-width:1200px;margin:auto;padding:24px}h1,h2{color:#17334d}article,section{background:white;padding:16px;border:1px solid #dbe3ea;border-radius:10px;margin:12px 0}video{width:100%;display:block;background:#111}#stage{position:relative;max-width:800px}#overlay{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}#variants{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}table{width:100%;border-collapse:collapse}th,td{text-align:left;border-bottom:1px solid #dbe3ea;padding:7px}button,select,input{font:inherit;padding:6px;margin:3px}input[type=number]{width:105px}.note{color:#526477}#budget{font-weight:bold}#bar{height:18px;background:#dbe3ea;position:relative;margin:8px 0}#bar span{position:absolute;background:#277d69;height:100%}</style></head><body><h1>ActionLens v0.41 • Activity Review</h1><p class="note">Predicted task groups and sampled boxes are experimental, not verified activities or physical contact. Editing creates a new export, not a change to the original job.</p><section><h2>Source and tracking</h2><div id="stage"><video id="source" controls preload="metadata" src="'''+esc(media.resolve().as_uri(),quote=True)+'''"></video><canvas id="overlay"></canvas></div><label><input id="show" type="checkbox" checked> Show sampled boxes and hand landmarks</label><p class="note">Overlay uses nearest detector sample within 0.55s; geometry may be approximate due to detector resize.</p></section><section><h2>Rendered variants</h2><div id="variants">'''+videos+'''</div><h3>Common reference timeline comparison</h3><table><thead><tr><th>Policy</th><th>Seconds</th><th>Pairs</th><th>Runs</th><th>Score</th><th>Reference events ≥50% covered</th></tr></thead><tbody>'''+metrics+'''</tbody></table></section><section><h2>Edit summary intervals</h2><select id="policy"></select><button id="load">Load policy</button><button id="add">Add clip</button><button id="download">Export edit JSON</button><div id="budget"></div><div id="bar"></div><table><thead><tr><th>Start (s)</th><th>End (s)</th><th>Actions</th></tr></thead><tbody id="edit"></tbody></table><p class="note">Export is rendered by the local v0.41 edit command after source and budget validation.</p></section><section><h2>Predicted chronological activity report</h2><input id="filter" placeholder="Filter groups or actions"><table><thead><tr><th>Start</th><th>End</th><th>Group</th><th>Dominant prediction</th><th>Score</th></tr></thead><tbody id="activities">'''+rows+'''</tbody></table></section><script>const D='''+payload+''';const video=document.getElementById('source'),canvas=document.getElementById('overlay'),ctx=canvas.getContext('2d'),edit=document.getElementById('edit'),policy=document.getElementById('policy');let clips=[];function seek(t){video.currentTime=t;video.scrollIntoView({block:'center'})}function draw(){const w=video.clientWidth,h=video.clientHeight;canvas.width=w;canvas.height=h;if(!document.getElementById('show').checked||!video.videoWidth)return;const o=D.observations.reduce((a,b)=>!a||Math.abs(b.time-video.currentTime)<Math.abs(a.time-video.currentTime)?b:a,null);if(!o||Math.abs(o.time-video.currentTime)>.55)return;ctx.lineWidth=2;ctx.font='12px system-ui';for(const x of o.observations){const [a,b,c,d]=x.box;ctx.strokeStyle=x.support>0?'#4ade80':'#38bdf8';ctx.fillStyle=ctx.strokeStyle;ctx.strokeRect(a*w,b*h,(c-a)*w,(d-b)*h);ctx.fillText(x.label+' #'+x.track_id,a*w,Math.max(12,b*h-4))}const f=D.hands.find(x=>x.time===o.time);if(f){ctx.fillStyle='#fde047';for(const hand of f.hands)for(const [x,y] of hand){ctx.beginPath();ctx.arc(x*w,y*h,2.5,0,Math.PI*2);ctx.fill()}}}video.addEventListener('timeupdate',draw);video.addEventListener('loadedmetadata',draw);window.addEventListener('resize',draw);document.getElementById('show').onchange=draw;function check(){let s=clips.slice().sort((a,b)=>a.start-b.start),total=0,ok=s.length>0&&s.length<=120;document.getElementById('bar').replaceChildren();for(let i=0;i<s.length;i++){const x=s[i];ok=ok&&Number.isFinite(x.start)&&Number.isFinite(x.end)&&x.start>=0&&x.end>x.start&&x.end<=D.duration&&(!i||s[i-1].end<=x.start);total+=x.end-x.start;if(x.end>x.start&&x.start>=0&&x.end<=D.duration){const span=document.createElement('span');span.style.left=x.start/D.duration*100+'%';span.style.width=(x.end-x.start)/D.duration*100+'%';document.getElementById('bar').append(span)}}ok=ok&&total<=D.duration*D.ratio+1e-7;document.getElementById('budget').textContent=total.toFixed(3)+' / '+(D.duration*D.ratio).toFixed(3)+' seconds — '+(ok?'valid':'invalid');document.getElementById('download').disabled=!ok;return ok?s:null}function table(){edit.replaceChildren();clips.forEach((x,i)=>{const tr=edit.insertRow();for(const k of ['start','end']){const el=document.createElement('input');el.type='number';el.step='any';el.value=x[k];el.oninput=()=>{x[k]=el.valueAsNumber;check()};tr.insertCell().append(el)}const cell=tr.insertCell();for(const [text,fn] of [['Seek',()=>seek(x.start)],['Remove',()=>{clips.splice(i,1);table()}]]){const b=document.createElement('button');b.textContent=text;b.onclick=fn;cell.append(b)}});check()}for(const n of Object.keys(D.plans)){const o=document.createElement('option');o.value=o.textContent=n;policy.append(o)}function load(){clips=D.plans[policy.value].map(x=>({...x}));table()}document.getElementById('load').onclick=load;document.getElementById('add').onclick=()=>{clips.push({start:video.currentTime,end:Math.min(D.duration,video.currentTime+1)});table()};document.getElementById('download').onclick=()=>{const s=check();if(!s)return;const a=document.createElement('a');const u=URL.createObjectURL(new Blob([JSON.stringify({schema:'actionlens-edit-v1',plan_sha256:D.plan_sha256,segments:s},null,2)],{type:'application/json'}));a.href=u;a.download='actionlens_edit.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};document.getElementById('filter').oninput=e=>{for(const r of document.querySelectorAll('#activities tr'))r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase())};load();</script></body></html>'''

def calibration_report(root):
    source=root/'reports/v400/experiment';hashes=prev.verify(source);r=read_json(source/'report.json');p=read_json(source/'plan.json');require(canonical_sha(p)==r['plan_sha256'],'Calibration lineage mismatch');result=crossfit(r);result['source_report_sha256']=hashes['report.json'];dest=root/'reports/v410/calibration.json';dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():require(read_json(dest)==result,'Calibration replay mismatch')
    else:write_report(dest,result)
    return result

def build(root,media,base_job,job,ratio=.15,policies=('reference','task_aware')):
    root=root.resolve();media=media.resolve();require(policies and len(set(policies))==len(policies) and set(policies)<=set(POLICIES),'Invalid render policies');prev.audit(root,media,base_job);base=prev.job_path(root,'v400',base_job);dest=prev.job_path(root,'v410',job);dest.parent.mkdir(parents=True,exist_ok=True);require(not dest.exists(),'Output exists');p=read_json(base/'plan.json');report=read_json(base/'report.json');older=prev.job_path(root,'v390',p['base_job']);identity=read_json(older/'plan.json')['identity'];verbs,nouns=prev.vocabulary(root,identity);r=analyze(report,nouns,verbs,ratio);frames=read_json(older/'detection_cache.json')['frames'] if report['detector_enabled'] else [];hands=[{'time':f['time'],'hands':f['hands']} for f in frames];ffmpeg,ffprobe=prev.require_video_tools();plan={'release':'0.41.0','base_job':base_job,'base_manifest':prev.verify(base),'source_sha256':file_digest(media),'ratio':ratio,'render_policies':list(policies),'implementation':file_digest(Path(__file__)),'automatic_promotion':False}
    require(shutil.disk_usage(dest.parent).free>=2*1024**3,'2 GiB reserve required')
    with prev.old.lock(dest.with_suffix('.lock')):
        require(not dest.exists(),'Output exists')
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            w=Path(td)/'job';w.mkdir();receipts={}
            for n in policies:
                print('V410 render',n,flush=True);receipts[n]=prev.render(media,w/(n+'.mp4'),r['plans'][n]['segments'],r['duration'],ratio,ffmpeg,ffprobe)
            r.update(status='CUSTOM_ACTIVITY_NOT_ACCURACY_VALIDATED',plan_sha256=canonical_sha(plan));write_report(w/'plan.json',plan);write_report(w/'report.json',r);write_report(w/'receipts.json',receipts);(w/'review.html').write_text(review(media,r,receipts,plan,hands),encoding='utf-8')
            with (w/'activities.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=['id','start','end','group','dominant_action','mean_score','distinct_pairs']);writer.writeheader();writer.writerows(r['activities'])
            require(prev.verify(base)==plan['base_manifest'] and file_digest(media)==plan['source_sha256'],'Source changed');prev.manifest(w);w.rename(dest)
    return audit(root,media,job)

def audit(root,media,job):
    root=root.resolve();media=media.resolve();w=prev.job_path(root,'v410',job);prev.verify(w);p=read_json(w/'plan.json');r=read_json(w/'report.json');require(file_digest(Path(__file__))==p['implementation'] and canonical_sha(p)==r['plan_sha256'] and file_digest(media)==p['source_sha256'],'Job lineage mismatch');base=prev.job_path(root,'v400',p['base_job']);require(prev.verify(base)==p['base_manifest'],'Base manifest changed');prev.audit(root,media,p['base_job']);bp=read_json(base/'plan.json');older=prev.job_path(root,'v390',bp['base_job']);verbs,nouns=prev.vocabulary(root,read_json(older/'plan.json')['identity']);rebuilt=analyze(read_json(base/'report.json'),nouns,verbs,p['ratio']);require(all(canonical_sha(r[k])==canonical_sha(v) for k,v in rebuilt.items()),'Activity replay mismatch');receipts=read_json(w/'receipts.json');require(set(receipts)==set(p['render_policies']),'Missing variants');_,ffprobe=prev.require_video_tools()
    for n,x in receipts.items():
        m=prev.probe_video(w/(n+'.mp4'),ffprobe);require(x['segments_sha256']==canonical_sha(r['plans'][n]['segments']) and x['summary_sha256']==file_digest(w/(n+'.mp4')) and x['source_sha256']==p['source_sha256'] and 0<x['actual_seconds']==m['duration_seconds']<=r['duration']*p['ratio'] and x['summary_has_audio']==m['has_audio'],'Media receipt mismatch')
    return {'status':'V410_ACTIVITY_INTEGRITY_PASS_NOT_ACCURACY_VALIDATED','job':job,'activities':len(r['activities']),'rendered':{k:v['actual_seconds'] for k,v in receipts.items()},'common_reference_metrics':r['common_reference_metrics']}

def render_edit(root,media,job,edit,output):
    root=root.resolve();media=media.resolve();audit(root,media,job);w=prev.job_path(root,'v410',job);p=read_json(w/'plan.json');r=read_json(w/'report.json');e=read_json(edit);require(e.get('schema')=='actionlens-edit-v1' and e.get('plan_sha256')==canonical_sha(p),'Edit lineage mismatch');segments=validate_edit(e['segments'],r['duration'],r['ratio']);dest=prev.job_path(root,'v410_edits',output);dest.parent.mkdir(parents=True,exist_ok=True);require(not dest.exists(),'Edit output exists');ffmpeg,ffprobe=prev.require_video_tools()
    with prev.old.lock(dest.with_suffix('.lock')):
        require(not dest.exists(),'Edit output exists')
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            tmp=Path(td)/'edit';tmp.mkdir();receipt=prev.render(media,tmp/'edited.mp4',segments,r['duration'],r['ratio'],ffmpeg,ffprobe);write_report(tmp/'edit.json',{'schema':'actionlens-edit-v1','plan_sha256':canonical_sha(p),'segments':segments});write_report(tmp/'receipt.json',receipt);prev.manifest(tmp);tmp.rename(dest)
    return {'status':'V410_EDIT_RENDERED_NOT_HUMAN_VALIDATED','folder':str(dest),**receipt}

def benchmark(root):
    """Recompute on the frozen five training videos; annotation scoring occurs after selection."""
    from . import interaction_detection_v370 as det
    from .epic_actions import read_actions,read_class_map
    from .training_cohort_v160 import ANNOTATION_REL
    root=root.resolve();prior=root/'reports/v400/experiment';priorhash=prev.verify(prior);priorplan=read_json(prior/'plan.json');priorreport=read_json(prior/'report.json');require(canonical_sha(priorplan)==priorreport['plan_sha256'],'v400 plan mismatch');entries,local,hashes,sp=det.verified_baseline(root);require(priorplan['baseline']==hashes and priorplan['annotation_sha256']==sp['annotation_sha256'],'Wrong cohort');vocab=root/'datasets/epic_kitchens/annotations_source';nounfile=vocab/'EPIC_100_noun_classes.csv';verbfile=vocab/'EPIC_100_verb_classes.csv';require(file_digest(nounfile)==priorplan['vocab_sha256'],'Noun vocabulary mismatch');nouns=read_class_map(nounfile);verbs=read_class_map(verbfile);require(set(nouns)==set(range(300)) and set(verbs)==set(range(97)),'Incomplete class maps');ffmpeg,_=prev.require_video_tools();require(canonical_sha(read_json(root/det.R/'plan.json'))==sem.V370_PLAN,'Detector plan mismatch');sem.verify_manifest(root/det.R/'experiment',sem.HASHES)
    plan={'release':'0.41.0','v400_manifest':priorhash,'implementation':file_digest(Path(__file__)),'vocab_hashes':[file_digest(verbfile),file_digest(nounfile)],'annotation_sha256':sp['annotation_sha256'],'ratio':.15,'automatic_promotion':False};scores={};details={}
    with dense.cache.acq.run_lock(root):
        for vid,e in sorted(entries.items()):
            cp=root/det.R/('detections_'+vid+'.json');require(file_digest(cp)==priorplan['cache_hashes'][vid],'Detection cache changed');c=read_json(cp);require(c['identity']=={'plan_sha256':sem.V370_PLAN,'media_sha256':e['media_sha256']} and c['frames_sha256']==canonical_sha(c['frames']),'Detection cache mismatch');media=dense.cache.acq.paths(root,e);d=e['duration'];motion=prev.motion_profile(prev.decode_gray_samples(media,ffmpeg,max_samples=1201));base=prev.analyze(local[vid]['rows'],c['frames'],motion,d,nouns,.15,local[vid]['summaries']['reference_diverse_motion']['segments']);base['duration']=d;r=analyze(base,nouns,verbs,.15);gt=read_actions(root/ANNOTATION_REL,vid);require(gt,'Missing annotations');scores[vid]={};details[vid]={}
            for name,s in r['plans'].items():
                covered=[sum(sem.overlap(g.start,g.end,x['start'],x['end']) for x in s['segments']) for g in gt];m=dict(r['common_reference_metrics'][name]);m.update(annotation_count=len(gt),annotations_half_covered=sum(x>=.5*(g.end-g.start) for x,g in zip(covered,gt)),annotation_duration_coverage=sum(covered)/sum(g.end-g.start for g in gt));scores[vid][name]=m;details[vid][name]=s['segments']
                if name!='task_aware':require(m['annotations_half_covered']==priorreport['per_video'][vid]['summaries'][name]['annotations_half_covered'],'Historical annotation parity mismatch')
            require(file_digest(media)==e['media_sha256'],'Media changed');print('V410 benchmark',vid,flush=True)
        require(prev.verify(prior)==priorhash and file_digest(root/ANNOTATION_REL)==plan['annotation_sha256'] and [file_digest(verbfile),file_digest(nounfile)]==plan['vocab_hashes'] and all(file_digest(root/det.R/('detections_'+vid+'.json'))==priorplan['cache_hashes'][vid] for vid in entries),'Inputs changed')
        report={'status':'TRAIN_V410_TASK_SUMMARY_COMPLETE_NO_PROMOTION','plan_sha256':canonical_sha(plan),'per_video':scores,'aggregate':sem.aggregate(scores),'automatic_promotion':False,'independent_test':False,'human_summary_f1':None,'limitations':['Previously inspected training cohort; all structural metrics use the same reference timeline.','Task proxies and annotation coverage do not validate human summary quality.']};dest=root/'reports/v410/experiment';dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            w=Path(td)/'experiment';w.mkdir();write_report(w/'plan.json',plan);write_report(w/'report.json',report);write_report(w/'publication_aggregate.json',{k:v for k,v in report.items() if k!='per_video'});write_report(w/'local_summary_plans.json',details);prev.manifest(w)
            if dest.exists():require(prev.verify(dest)==prev.verify(w),'Benchmark replay mismatch')
            else:w.rename(dest)
    return report
