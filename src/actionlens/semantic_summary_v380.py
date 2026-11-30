"""Frozen training-cohort summary optimization; no automatic promotion.
Selection takes predictions and detector evidence only; labels enter evaluation later.
"""
from collections import Counter
from pathlib import Path
import bisect, copy, html, math, re, shutil, subprocess, tempfile
from . import interaction_detection_v370 as prev
from . import interaction_timeline_v360 as old
from .training_cohort_v160 import canonical_sha,file_digest,read_json,ANNOTATION_REL
from .epic_actions import read_actions,read_class_map
from .video_baseline import require_video_tools,encode_highlights
from .video_probe import probe_video

OUT=Path('reports/v380/experiment'); PLAN=Path('reports/v380/plan.json')
HASHES={'local_interactions.json':'5bcc35f7578cea56e2eaab1dc779a6317e996ec493737d319c7bc705e1e0f443','publication_aggregate.json':'48f2517fd0ff9bbee8b8d35fcbda3b953a0e409cc481396d469295a5ec95d85d','report.json':'da6edbc023044686eff10714ae52402ba4b9c4e00c6c84035c4f8a26b6ec0a85','review.html':'86616643b3c9bf53f7d228463e35cad0032f5817df556705f6a95227a0869b3b'}
V370_PLAN='f8607fba04b836aacf999bbe46edb50bcf4b96dfb2f94b862417a241c8df4d23'
RULE={'ratio':.15,'min_clip':2.5,'max_clip':10.,'max_segments':80,'large_box_area':.45,'confidence':.40,'novelty':.25,'motion':.12,'interaction':.10,'rarity':.08,'coverage':.05,'cut_penalty':.12}
MODES=('coherent_motion','coherent_fused','coherent_semantic','coherent_temporal')
require=old.require

def overlap(a,b,c,d):return max(0.,min(b,d)-max(a,c))
def label(s):return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
ALIASES={'refrigerator':{'fridge','refrigerator'},'cup':{'cup','mug'},'bottle':{'bottle'},'bowl':{'bowl'},'oven':{'oven'},'knife':{'knife'},'spoon':{'spoon'},'fork':{'fork'},'sink':{'sink'},'microwave':{'microwave'},'banana':{'banana'},'apple':{'apple'},'orange':{'orange'},'carrot':{'carrot'}}
def compatible(name,noun,vocab):
    row=vocab.get(noun,{})
    names={label(x) for x in [row.get('key',''),*row.get('instances',[])]}
    n=label(name)
    return bool(names & ALIASES.get(n,{n})) and bool(n)

def features(local,det,policy,vocab,mode):
    duration=local['duration'];require(det['duration']==duration and local.get('media_sha256')==det.get('media_sha256'),'Mismatched video')
    rows=copy.deepcopy(local['rows']); require(rows and det['features'],'Missing timeline or detections')
    times=[f['time'] for f in det['features']]; require(times==list(range(len(times))),'Invalid detection grid')
    # Episodes carry only their terminal box, so use area as an approximate suppression cue.
    episodes=det['episodes']; result=[]
    for e in episodes:
        b=e['box'];require(len(b)==4 and all(math.isfinite(x) and 0<=x<=1 for x in b) and b[0]<b[2] and b[1]<b[3] and 0<=e['start']<e['end']<=duration,'Invalid episode')
    for r in rows:
        t=r['center']; j=bisect.bisect_left(times,t);f=det['features'][min(range(max(0,j-1),min(len(times),j+1)),key=lambda i:abs(times[i]-t))];p=r[policy]
        support=0.
        if mode!='coherent_motion' and abs(f['time']-t)<=1.1:
            for e in episodes:
                if e['start']<=f['time']<e['end'] and f['persistent_objects']>0:
                    b=e['box'];area=(b[2]-b[0])*(b[3]-b[1]);factor=min(1.,RULE['large_box_area']/max(area,1e-9))
                    if mode in ('coherent_semantic','coherent_temporal') and not compatible(e['label'],p['noun_class'],vocab):continue
                    support=max(support, f['support']*factor)
        motion=r['motion']['relative_lower_change'];require(all(math.isfinite(x) and 0<=x<=1 for x in (motion,support,p['confidence'])),'Invalid evidence')
        result.append({'start':r['start'],'end':r['end'],'verb_class':p['verb_class'],'noun_class':p['noun_class'],'confidence':p['confidence'],'motion':min(1.,motion/.1),'interaction':support})
    return result

def validate_cells(cells,duration):
    require(math.isfinite(duration) and 1<=duration<=3600 and cells,'Invalid duration/cells');end=0.
    for c in cells:
        require(abs(c['start']-end)<1e-6 and c['start']<c['end']<=duration+1e-8,'Cells must partition video')
        require(all(math.isfinite(c[k]) and 0<=c[k]<=1 for k in ('confidence','motion','interaction')),'Bad evidence');end=c['end']
    require(abs(end-duration)<1e-6,'Incomplete tail')

def describe(cells, a,b,ends=None):
    require(a<b,'Empty clip');ends=ends if ends is not None else [c['end'] for c in cells];i=bisect.bisect_right(ends,a);mass=Counter();conf=mot=inter=0.
    while i<len(cells) and cells[i]['start']<b:
        c=cells[i];dt=overlap(a,b,c['start'],c['end']);mass[old.pair(c)]+=dt;conf+=dt*c['confidence'];mot+=dt*c['motion'];inter+=dt*c['interaction'];i+=1
    return mass,conf/(b-a),mot/(b-a),inter/(b-a)

def candidates(cells,duration):
    # Boundaries between actions; split long actions on a bounded grid to avoid excluding them.
    points=[0.];last=0.
    for i,c in enumerate(cells):
        if i==len(cells)-1 or old.pair(c)!=old.pair(cells[i+1]) or c['end']-last>=5.:
            points.append(c['end']);last=c['end']
    ends=[c['end'] for c in cells];out=[]
    for i,a in enumerate(points[:-1]):
        for b in points[i+1:]:
            if b-a>RULE['max_clip']+1e-8:break
            if b-a>=RULE['min_clip']-1e-8:
                mass,conf,mot,inter=describe(cells,a,b,ends);out.append((a,b,mass,conf,mot,inter))
    return out

def structural(cells,segments,duration):
    validate_cells(cells,duration);last=0.;mass=Counter();confidence=0.;cuts=0;ends=[c['end'] for c in cells];whole=0.;prev_end=None
    for s in segments:
        a,b=s['start'],s['end'];require(0<=a<b<=duration+1e-8 and a>=last-1e-8,'Invalid selected interval')
        m,c,_,_=describe(cells,a,b,ends);mass.update(m);confidence+=c*(b-a);last=b;whole+=b-a
        if prev_end is None or a>prev_end+1e-7:cuts+=1
        prev_end=b
    require(whole<=duration*RULE['ratio']+1e-7,'Budget exceeded')
    return {'selected_seconds':whole,'unused_seconds':max(0.,duration*.15-whole),'clips':len(segments),'continuous_runs':cuts,'mean_run_seconds':whole/max(1,cuts),'distinct_pairs':sum(x>=.5-1e-8 for x in mass.values()),'mean_confidence':confidence/max(whole,1e-9),'covered_quarters':sum(any(overlap(s['start'],s['end'],q*duration/4,(q+1)*duration/4)>0 for s in segments) for q in range(4))}

def optimize(cells,duration):
    validate_cells(cells,duration);pool=candidates(cells,duration);total=Counter();seen=Counter();quarters=Counter();selected=[];remaining=.15*duration;ends=[c['end'] for c in cells]
    for c in cells:total[old.pair(c)]+=c['end']-c['start']
    def score(x):
        a,b,m,conf,mot,inter=x;dt=b-a;q=min(3,int(4*(a+b)/2/duration));nov=sum(v/(1+seen[k]/3)**.5 for k,v in m.items())/dt;rare=sum(v/(1+total[k]/10)**.5 for k,v in m.items())/dt
        return .40*conf+.25*nov+.12*mot+.10*inter+.08*rare+.05/(1+quarters[q])**.5-.12/dt
    while remaining>=RULE['min_clip']-1e-8 and pool and len(selected)<RULE['max_segments']:
        feasible=[x for x in pool if x[1]-x[0]<=remaining+1e-8]
        if not feasible:break
        x=max(feasible,key=lambda x:(round(score(x),12),x[1]-x[0],-x[0]));a,b,m,conf,_,_=x;selected.append({'start':a,'end':b,'importance':round(score(x),8)});seen.update(m);quarters[min(3,int(4*(a+b)/2/duration))]+=1;remaining-=b-a
        pool=[p for p in pool if overlap(a,b,p[0],p[1])<1e-8]
    # Fill a remaining gap >= one second, preserving existing selections. A short tail is explicitly allowed.
    if remaining>=1.-1e-8 and len(selected)<RULE['max_segments']:
        available=[];ordered=sorted(selected,key=lambda s:s['start']);gaps=list(zip([0.]+[s['end'] for s in ordered],[s['start'] for s in ordered]+[duration]))
        for a,b in gaps:
            length=min(remaining,b-a,RULE['max_clip'])
            if length<1.-1e-8:continue
            for start in sorted({a,b-length,*[c['start'] for c in cells if a<=c['start']<=b-length]}):
                end=min(b,start+length);mass,conf,mot,inter=describe(cells,start,end,ends);available.append((start,end,mass,conf,mot,inter))
        if available:
            x=max(available,key=lambda x:(round(score(x),12),x[1]-x[0],-x[0]));selected.append({'start':x[0],'end':x[1],'importance':round(score(x),8)})
    selected.sort(key=lambda s:s['start']);require(selected,'No feasible clips')
    # Merge touching intervals for rendering; retain score only as selection metadata.
    merged=[]
    for s in selected:
        if merged and abs(merged[-1]['end']-s['start'])<=1e-8:merged[-1]['end']=s['end']
        else:merged.append({'start':s['start'],'end':s['end']})
    return {'segments':merged,'target_seconds':duration*.15,**structural(cells,merged,duration)}

def compare(local,det,vocab=None):
    vocab=vocab or {};duration=local['duration'];base=features(local,det,'reference',vocab,'coherent_motion');out={}
    for name,s in local['summaries'].items():
        policy='candidate' if name.startswith('candidate') else 'reference';cells=features(local,det,policy,vocab,'coherent_motion');out[name]={'segments':s['segments'],'target_seconds':duration*.15,**structural(cells,s['segments'],duration)}
    for name,s in det['summaries'].items():
        if name=='reference_diverse_motion':continue
        source=local
        if name=='interaction_gated':
            source=copy.deepcopy(local);times=[f['time'] for f in det['features']]
            for r in source['rows']:
                j=bisect.bisect_left(times,r['center']);f=det['features'][min(range(max(0,j-1),min(len(times),j+1)),key=lambda i:abs(times[i]-r['center']))]
                if abs(f['time']-r['center'])>1.1 or not f['persistent_objects']:r['candidate']=r['reference']
        cells=features(source,det,'candidate' if name=='interaction_gated' else 'reference',vocab,'coherent_motion');out['v370_'+name]={'segments':s['segments'],'target_seconds':duration*.15,**structural(cells,s['segments'],duration)}
    for mode in MODES:
        if mode in ('coherent_semantic','coherent_temporal') and not vocab:continue
        policy='candidate' if mode=='coherent_temporal' else 'reference';out[mode]=optimize(features(local,det,policy,vocab,mode),duration)
    return out

def verify_manifest(target,expected):
    actual={}
    for line in (target/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        h,n=line.split('  ',1);require(n in expected and n not in actual,'Invalid manifest');actual[n]=h
    require(actual==expected and all(file_digest(target/n)==h for n,h in expected.items()),'Evidence changed')

def aggregate(per):
    out={}
    for name in next(iter(per.values())):
        p=[v[name] for v in per.values()];out[name]={'videos':len(p),'total_selected_seconds':sum(x['selected_seconds'] for x in p),'total_target_seconds':sum(x['target_seconds'] for x in p),'mean_distinct_pairs':sum(x['distinct_pairs'] for x in p)/len(p),'total_continuous_runs':sum(x['continuous_runs'] for x in p),'mean_run_seconds':sum(x['selected_seconds'] for x in p)/max(1,sum(x['continuous_runs'] for x in p)),'mean_confidence':sum(x['mean_confidence'] for x in p)/len(p),'videos_within_one_second':sum(x['unused_seconds']<1.000001 for x in p),'human_summary_f1':None}
        if 'annotations_half_covered' in p[0]:out[name].update(annotations_half_covered=sum(x['annotations_half_covered'] for x in p),annotation_count=sum(x['annotation_count'] for x in p),mean_annotation_duration_coverage=sum(x['annotation_duration_coverage'] for x in p)/len(p))
    return out

def run(root,mode):
    require(mode in ('run','audit'),'Invalid mode');root=root.resolve()
    with old.cache.acq.run_lock(root):
        entries,local,_,sp=prev.verified_baseline(root);target37=old.pilot.safe_path(root,prev.R/'experiment');verify_manifest(target37,HASHES);p37=read_json(root/prev.R/'plan.json');require(canonical_sha(p37)==V370_PLAN and read_json(target37/'report.json')['plan_sha256']==canonical_sha(p37),'Wrong v370 plan');det=read_json(target37/'local_interactions.json');require(set(local)==set(det),'Cohort mismatch')
        vocabpath=root/'datasets/epic_kitchens/annotations_source/EPIC_100_noun_classes.csv';vocab=read_class_map(vocabpath);require(set(vocab)==set(range(300)),'Incomplete noun dictionary')
        plan={'release':'0.38.0','rules':RULE,'aliases':{k:sorted(v) for k,v in ALIASES.items()},'v360_manifest':prev.BASE_HASHES,'v370_manifest':HASHES,'vocab_sha256':file_digest(vocabpath),'annotation_sha256':sp['annotation_sha256'],'implementation':file_digest(Path(__file__)),'automatic_promotion':False}
        pp=old.pilot.safe_path(root,PLAN);pp.parent.mkdir(parents=True,exist_ok=True)
        if pp.exists():require(read_json(pp)==plan,'Frozen v380 plan changed')
        else:require(mode=='run','Missing plan');old.write_json(pp,plan)
        per={};details={}
        for vid in sorted(entries):
            require(local[vid]['media_sha256']==det[vid]['media_sha256']==entries[vid]['media_sha256'],'Source mismatch');plans=compare(local[vid],det[vid],vocab);details[vid]=plans;gt=read_actions(root/ANNOTATION_REL,vid);require(gt and all(g.video_id==vid for g in gt),'Missing labels');metrics={}
            for name,s in plans.items():
                covered=[sum(overlap(g.start,g.end,x['start'],x['end']) for x in s['segments']) for g in gt];metrics[name]={k:v for k,v in s.items() if k!='segments'};metrics[name].update(annotation_count=len(gt),annotations_half_covered=sum(c>=.5*(g.end-g.start) for c,g in zip(covered,gt)),annotation_duration_coverage=sum(covered)/sum(g.end-g.start for g in gt))
            per[vid]=metrics;print('V380',vid,len(plans),'summary policies',flush=True)
        require(file_digest(vocabpath)==plan['vocab_sha256'] and file_digest(root/ANNOTATION_REL)==plan['annotation_sha256'],'Inputs changed')
        report={'status':'TRAIN_COHERENT_SUMMARY_COMPLETE_NO_PROMOTION','plan_sha256':canonical_sha(plan),'aggregate':aggregate(per),'per_video':per,'weights_updated':False,'development_labels_scored':False,'independent_test':False,'automatic_promotion':False,'limitations':['Training cohort previously inspected; annotation overlap is not human summary F1.','Exact noun aliases are conservative, not validated semantic equivalences.','Episode terminal box size and frame-level support are approximate, not object-specific contact evidence.','No camera-motion compensation; previous motion proxy retained.','Temporal candidate is evaluated, never automatically promoted.']}
        target=old.pilot.safe_path(root,OUT)
        with tempfile.TemporaryDirectory(dir=pp.parent) as td:
            w=Path(td)/'experiment';w.mkdir();old.write_json(w/'report.json',report);old.write_json(w/'publication_aggregate.json',{k:v for k,v in report.items() if k!='per_video'});old.write_json(w/'local_summary_plans.json',details)
            lines=['<!doctype html><meta charset=utf-8><title>ActionLens summary comparison</title><style>body{font:15px system-ui;max-width:1100px;margin:2em auto}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}textarea{width:95%}</style><h1>Summary comparison — training only</h1><p>Inspect clips before judging quality. No human scores collected.</p><table><tr><th>Policy</th><th>Runs</th><th>Mean pairs</th><th>Half-covered annotations</th></tr>']
            for n,a in report['aggregate'].items():lines.append(f'<tr><td>{html.escape(n)}</td><td>{a["total_continuous_runs"]}</td><td>{a["mean_distinct_pairs"]:.1f}</td><td>{a["annotations_half_covered"]}</td></tr>')
            lines.append('</table>')
            for vid,plans in details.items():
                lines.append('<h2>'+html.escape(vid)+'</h2>')
                for n,s in plans.items():lines.append('<details><summary>'+html.escape(n)+f' — {s["continuous_runs"]} runs</summary><p>'+', '.join(f'{x["start"]:.2f}–{x["end"]:.2f}s' for x in s['segments'])+'</p></details>')
            lines.append('<h2>Human review instructions</h2><p>Compare anonymized previews in randomized order. Rate relevance, completeness, coherence, redundancy (reverse scored), and audio continuity on 1–5 scales. Record reviewer ID, video, anonymous version and ratings in the supplied CSV. Do not treat training annotation coverage as human ratings.</p>');(w/'review.html').write_text('\n'.join(lines),encoding='utf-8')
            (w/'human_review_template.csv').write_text('reviewer_code,video_code,anonymous_version,relevance_1_5,completeness_1_5,coherence_1_5,low_redundancy_1_5,audio_continuity_1_5,notes\n',encoding='utf-8')
            (w/'SHA256SUMS.txt').write_text(''.join(f'{file_digest(f)}  {f.name}\n' for f in sorted(w.iterdir())),encoding='utf-8')
            if target.exists():require({f.name:file_digest(f) for f in target.iterdir()}=={f.name:file_digest(f) for f in w.iterdir()},'Existing experiment differs')
            else:require(mode=='run','Missing completed report');w.rename(target)
        return report

def render_strict(media,dest,segments,duration,ffmpeg,ffprobe):
    require(media.resolve()!=dest.resolve() and not dest.exists(),'Refuse overwrite');seconds=sum(s['end']-s['start'] for s in segments);require(segments and seconds<=.15*duration+1e-7 and all(0<=s['start']<s['end']<=duration for s in segments) and all(a['end']<=b['start']+1e-8 for a,b in zip(segments,segments[1:])),'Invalid render plan')
    src=probe_video(media,ffprobe);require(src['probe_status']=='PROBED_UNVERIFIED','Cannot probe source');audio=src['has_audio'];require(abs(src['duration_seconds']-duration)<=.01,'Source duration mismatch');digest=file_digest(media);budget=.15*duration
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        raw=Path(td)/'raw.mp4';encode_highlights(media,raw,segments,ffmpeg,audio=audio);meta=probe_video(raw,ffprobe);require(meta['probe_status']=='PROBED_UNVERIFIED','Cannot probe summary');trimmed=False
        if meta['duration_seconds']>budget:
            # Reencode with a conservative video/audio frame safety allowance; verify actual container duration.
            for safety in (.15,.30,.50):
                out=Path(td)/'trim.mp4';cap=min(seconds,budget)-safety;require(cap>0,'Budget too short');cmd=[ffmpeg,'-hide_banner','-nostdin','-y','-loglevel','error','-i',str(raw),'-t',f'{cap:.6f}','-map','0:v:0','-c:v','libx264','-preset','veryfast','-crf','24']
                cmd+=['-map','0:a:0','-c:a','aac','-b:a','128k'] if audio else ['-an'];subprocess.run(cmd+['-movflags','+faststart',str(out)],check=True,timeout=1800);meta=probe_video(out,ffprobe)
                if meta['probe_status']=='PROBED_UNVERIFIED' and meta['duration_seconds']<=budget:raw=out;trimmed=True;break
        require(meta['probe_status']=='PROBED_UNVERIFIED' and meta['has_audio']==audio and 0<meta['duration_seconds']<=budget and abs(meta['duration_seconds']-seconds)<=max(.7,len(segments)*.06),'Strict duration or audio check failed');require(file_digest(media)==digest,'Source changed');raw.rename(dest)
    return {'status':'LOCAL_STRICT_PREVIEW_NOT_HUMAN_VALIDATED','source_sha256':digest,'summary_sha256':file_digest(dest),'planned_seconds':seconds,'actual_seconds':meta['duration_seconds'],'target_seconds':budget,'source_has_audio':audio,'summary_has_audio':meta['has_audio'],'trimmed_for_budget':trimmed}

def render(root,vid,policy):
    root=root.resolve();ffmpeg,ffprobe=require_video_tools();require(policy in MODES or policy=='reference_diverse_motion','Unsupported preview policy')
    with old.cache.acq.run_lock(root):
        entries,_,_,_=prev.verified_baseline(root);require(vid in entries,'Outside frozen cohort');target=old.pilot.safe_path(root,OUT);manifest={}
        for line in (target/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
            h,n=line.split('  ',1);require(n in ('report.json','publication_aggregate.json','local_summary_plans.json','review.html','human_review_template.csv') and n not in manifest,'Invalid manifest');manifest[n]=h
        require(len(manifest)==5,'Missing manifest entries');verify_manifest(target,manifest);plan=read_json(root/PLAN);require(plan['implementation']==file_digest(Path(__file__)) and read_json(target/'report.json')['plan_sha256']==canonical_sha(plan),'Plan changed');s=read_json(target/'local_summary_plans.json')[vid][policy];e=entries[vid];media=old.cache.acq.paths(root,e);dest=old.pilot.safe_path(root,Path('reports/v380/previews')/vid/policy);require(not dest.exists(),'Preview already exists');dest.parent.mkdir(parents=True,exist_ok=True);require(shutil.disk_usage(root).free>2*1024**3,'2 GiB reserve required')
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            w=Path(td)/'preview';w.mkdir();r=render_strict(media,w/'summary.mp4',s['segments'],e['duration'],ffmpeg,ffprobe);r.update(policy=policy,video_id=vid,plan_sha256=canonical_sha(plan),segments_sha256=canonical_sha({'segments':s['segments']}));old.write_json(w/'receipt.json',r);w.rename(dest)
        return r
