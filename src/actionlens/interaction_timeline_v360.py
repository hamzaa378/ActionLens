"""Train-only dense event/summary experiment. Visual change is a proxy, not hand detection.
Candidate generation never receives annotations. No default policy promotion.
"""
from collections import Counter
from pathlib import Path
import bisect, math, json, tempfile, html, shutil
import numpy as np
from . import spatial_recognition_v340 as spatial, third_cache_v320 as third
from . import expanded_cache_v260 as cache, adaptive_context_v210 as fusion
from . import adaptive_spatial_v350 as stageb, proxy_pilot_v330 as pilot
from .training_cohort_v160 import canonical_sha, file_digest, read_json, ANNOTATION_REL, CHECKPOINT_REL, CohortError
from .video_baseline import decode_gray_samples, require_video_tools, encode_highlights
from .video_probe import probe_video
from .epic_actions import read_actions
from .performance_v110 import _gt_alignment
from .action_eval import detection_metrics, validate_predictions

DIR=Path('reports/v360'); PLAN=DIR/'plan.json'; OUT=DIR/'experiment'
RULE={'margin_max':.15,'candidate_ratio_min':.45,'stable_neighbor_count':2,'ratio':.15,'max_clip_seconds':6.,'min_clip_seconds':1.,'max_segments':80,'motion_weight':.15,'confidence_weight':.55,'diversity_weight':.20,'time_weight':.10}

def require(ok,msg):
    if not ok:raise CohortError(msg)

def pair(p):return (p['verb_class'],p['noun_class'])

def motion_profile(frames):
    require(len(frames)>=2,'At least two frames required')
    rows=[];prev=None;last=-1
    for frame in frames:
        t=frame.timestamp;require(math.isfinite(t) and t>last and t>=0 and len(frame.grayscale)==64*36,'Invalid sample')
        x=np.frombuffer(frame.grayscale,dtype=np.uint8).astype(np.float64).reshape(36,64)/255
        if prev is None:g=local=0.
        else:
            d=np.abs(x-prev);g=float(d.mean());local=float(d[18:,:].mean())
        rows.append({'time':t,'global_change':round(g,8),'lower_change':round(local,8),'relative_lower_change':round(max(0.,local-g),8)})
        prev=x;last=t
    return rows

def dense_rows(records,duration,motion):
    require(records and len(records)==len(cache.grid(duration,1.)),'Incomplete dense grid')
    require(motion and all(math.isfinite(x['time']) and 0<=x['time']<=duration+1 for x in motion),'Invalid motion timing')
    require(all(all(math.isfinite(x[k]) and 0<=x[k]<=1 for k in ('global_change','lower_change','relative_lower_change')) for x in motion),'Invalid motion features')
    times=[x['time'] for x in motion];require(all(a<b for a,b in zip(times,times[1:])) and times[0]<=.51 and times[-1]>=duration-1.51,'Incomplete motion samples')
    centers=[];tops=[]
    for r,interval in zip(records,cache.grid(duration,1.)):
        require(r['interval']==list(interval),'Grid mismatch')
        centers.append(sum(interval)/2);tops.append(fusion.top5(fusion.blend(fusion.probabilities(r['probabilities']),spatial.TEMPORAL['long70'])))
    # Voronoi cells around actual clip centers; tails extrapolate to video bounds.
    edges=[0.]+[round((a+b)/2,6) for a,b in zip(centers,centers[1:])]+[duration]
    require(all(a<b for a,b in zip(edges,edges[1:])),'Non-increasing temporal cells')
    rows=[]
    for i,(c,top) in enumerate(zip(centers,tops)):
        j=bisect.bisect_left(times,c);idx=min(range(max(0,j-1),min(len(times),j+1)),key=lambda k:abs(times[k]-c))
        require(abs(times[idx]-c)<=1.51,'Missing aligned frame sample')
        base=top[0];margin=base['confidence']-top[1]['confidence'];chosen=base
        if 0<i<len(tops)-1 and margin<=RULE['margin_max']:
            left,right=tops[i-1][0],tops[i+1][0]
            if pair(left)==pair(right) and pair(left)!=pair(base):
                # Candidate must already be in the center top-five; no invented class.
                candidate=next((p for p in top[1:] if pair(p)==pair(left)),None)
                if candidate and candidate['confidence']>=RULE['candidate_ratio_min']*base['confidence']:chosen=candidate
        rows.append({'index':i,'window':records[i]['interval'],'center':c,'start':edges[i],'end':edges[i+1], 'reference':base,'candidate':chosen,'margin':round(margin,8),'changed':pair(base)!=pair(chosen),'motion':motion[idx]})
    return rows

def events(rows,policy):
    require(policy in ('reference','candidate'),'Unknown policy');out=[]
    for row in rows:
        p=row[policy];length=row['end']-row['start'];require(length>0,'Invalid cell')
        if out and pair(out[-1])==pair(p) and abs(out[-1]['end']-row['start'])<1e-6:
            e=out[-1];e['end']=row['end'];e['_mass']+=length*p['confidence'];e['_motion']+=length*row['motion']['relative_lower_change'];e['cells']+=1
        else:out.append({'start':row['start'],'end':row['end'],'verb_class':p['verb_class'],'noun_class':p['noun_class'],'_mass':length*p['confidence'],'_motion':length*row['motion']['relative_lower_change'],'cells':1})
    for e in out:
        length=e['end']-e['start'];e['confidence']=round(e.pop('_mass')/length,8);e['motion']=round(e.pop('_motion')/length,8)
    return out

def select_summary(items,duration,mode):
    require(mode in ('confidence','diverse_motion'),'Unknown selector')
    require(math.isfinite(duration) and 1<=duration<=3600 and items,'Invalid summary input')
    chunks=[];last=0.
    for e in items:
        require(0<=e['start']<e['end']<=duration+1e-8 and abs(e['start']-last)<1e-6,'Events must partition video')
        require(all(math.isfinite(e[k]) and 0<=e[k]<=1 for k in ('confidence','motion')),'Invalid evidence')
        n=math.ceil((e['end']-e['start'])/RULE['max_clip_seconds']);step=(e['end']-e['start'])/n
        for i in range(n):chunks.append({**e,'start':e['start']+i*step,'end':e['end'] if i==n-1 else e['start']+(i+1)*step})
        last=e['end']
    require(abs(last-duration)<1e-6,'Missing timeline tail')
    budget=duration*RULE['ratio'];remaining=budget;chosen=[];used=Counter();quarters=Counter()
    while remaining>=RULE['min_clip_seconds']-1e-8 and chunks and len(chosen)<RULE['max_segments']:
        feasible=[(i,e) for i,e in enumerate(chunks) if e['end']-e['start']>=RULE['min_clip_seconds']-1e-8]
        if not feasible:break
        def score(e):
            q=min(3,int(4*e['start']/duration))
            if mode=='confidence':return e['confidence']
            return .55*e['confidence']+.15*min(1.,e['motion']/.10)+.20/math.sqrt(1+used[pair(e)])+.10/math.sqrt(1+quarters[q])
        idx,e=max(feasible,key=lambda x:(round(score(x[1]),12),min(remaining,x[1]['end']-x[1]['start']),-x[1]['start']))
        chunks.pop(idx);length=min(remaining,e['end']-e['start']);a=e['start'];b=a+length
        chosen.append({'start':a,'end':b,'verb_class':e['verb_class'],'noun_class':e['noun_class'],'confidence':e['confidence'],'importance':round(score(e),8)})
        used[pair(e)]+=1;quarters[min(3,int(4*a/duration))]+=1;remaining-=length
    chosen.sort(key=lambda e:e['start']);actual=sum(e['end']-e['start'] for e in chosen)
    require(actual<=budget+1e-7 and all(a['end']<=b['start']+1e-8 for a,b in zip(chosen,chosen[1:])),'Budget or overlap violation')
    return {'mode':mode,'target_seconds':budget,'selected_seconds':actual,'unused_seconds':max(0.,budget-actual),'distinct_pairs':len(used),'segments':chosen,'budget_filled_within_one_second':budget-actual<1.000001}

def evaluate(rows,ev,summaries,gt,vid,duration):
    # Ground truth enters only here, after all predictions and selection are complete.
    require(gt and all(g.video_id==vid for g in gt),'Invalid ground truth')
    eligible=Counter();correct=Counter();fix=loss=0
    for r in rows:
        g,reason=_gt_alignment({'window_start':r['window'][0],'window_end':r['window'][1]},gt);eligible[reason]+=1
        if g is None:continue
        truth=(g.verb_class,g.noun_class);a=pair(r['reference'])==truth;b=pair(r['candidate'])==truth
        correct['reference']+=a;correct['candidate']+=b;fix+=b and not a;loss+=a and not b
    maps={k:detection_metrics(gt,validate_predictions(v,video_id=vid,duration=duration)) for k,v in ev.items()}
    coverage={}
    for k,s in summaries.items():
        overlap=[sum(max(0.,min(g.end,x['end'])-max(g.start,x['start'])) for x in s['segments']) for g in gt]
        coverage[k]={'annotation_count':len(gt),'annotations_half_covered':sum(x>=.5*(g.end-g.start) for x,g in zip(overlap,gt)),'annotation_instance_duration_coverage':sum(overlap)/sum(g.end-g.start for g in gt),'human_summary_f1':None}
    return {'alignment':dict(eligible),'correct':{k:correct[k] for k in ('reference','candidate')},'corrected':fix,'introduced':loss,'temporal_detection':maps,'summary_annotation_coverage':coverage}

def write_json(path,obj):path.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def run(root,mode):
    require(mode in ('run','audit'),'Invalid mode');root=root.resolve()
    # Previous audit verifies original media, caches, annotations, checkpoint and receipts.
    prior=stageb.run(root,'audit');require(prior['status']=='TRAIN_ADAPTIVE_SPATIAL_COMPLETE_NO_PROMOTION','Stage B not complete')
    ffmpeg,_=require_video_tools()
    with cache.acq.run_lock(root):
        sp=read_json(root/spatial.PLAN);p=read_json(root/third.PLAN)
        require(canonical_sha(sp)==stageb.FROZEN_V340 and canonical_sha(p)==sp['v320_plan_sha256'],'Frozen source plan mismatch')
        ann=root/ANNOTATION_REL;require(file_digest(ann)==sp['annotation_sha256'],'Annotation mismatch')
        plan={'release':'0.36.0','rules':RULE,'spatial_plan':canonical_sha(sp),'stageb_report':canonical_sha(prior),'implementation':file_digest(Path(__file__)),'scope':'TRAIN_ONLY','automatic_promotion':False}
        planpath=pilot.safe_path(root,PLAN);planpath.parent.mkdir(parents=True,exist_ok=True)
        if planpath.exists():require(read_json(planpath)==plan,'Frozen v360 plan changed')
        else:
            require(mode=='run','Missing plan');
            with planpath.open('x',encoding='utf-8') as f:json.dump(plan,f,sort_keys=True,indent=2)
        target=pilot.safe_path(root,OUT);per={};local={}
        with tempfile.TemporaryDirectory(dir=target.parent,prefix='.v360_') as td:
            work=Path(td)/'experiment';work.mkdir()
            for item in sp['videos']:
                e=item['entry'];vid=e['video_id'];duration=e['duration'];require(e['role']=='additional_train' and p['all_roles'][vid]=='additional_train','Non-training source')
                cp=cache.target(root,e,third.DIR);media=cache.acq.paths(root,e)
                require(file_digest(cp)==item['cache_sha256'] and file_digest(media)==e['media_sha256'],'Original inputs changed')
                records=cache.validate(read_json(cp),p,e)
                motion=motion_profile(decode_gray_samples(media,ffmpeg,max_samples=3601))
                rows=dense_rows(records,duration,motion);ev={k:events(rows,k) for k in ('reference','candidate')}
                summaries={'reference_confidence':select_summary(ev['reference'],duration,'confidence'),'reference_diverse_motion':select_summary(ev['reference'],duration,'diverse_motion'),'candidate_diverse_motion':select_summary(ev['candidate'],duration,'diverse_motion')}
                local[vid]={'duration':duration,'media_sha256':e['media_sha256'],'rows':rows,'events':ev,'summaries':summaries}
                per[vid]={'anchors':len(rows),'changed':sum(r['changed'] for r in rows),'events':{k:len(v) for k,v in ev.items()},'summaries':{k:{a:b for a,b in s.items() if a!='segments'} for k,s in summaries.items()},'evaluation':evaluate(rows,ev,summaries,read_actions(ann,vid),vid,duration)}
                require(file_digest(cp)==item['cache_sha256'] and file_digest(media)==e['media_sha256'],'Inputs changed during run')
                print('V360:',vid,len(rows),'anchors',len(ev['candidate']),'events',flush=True)
            require(file_digest(ann)==sp['annotation_sha256'] and file_digest(root/CHECKPOINT_REL)==sp['checkpoint_sha256'],'Protected inputs changed')
            aggregate={'anchors':sum(v['anchors'] for v in per.values()),'eligible':sum(v['evaluation']['alignment'].get('matched',0) for v in per.values()),'reference_correct':sum(v['evaluation']['correct']['reference'] for v in per.values()),'candidate_correct':sum(v['evaluation']['correct']['candidate'] for v in per.values()),'corrected':sum(v['evaluation']['corrected'] for v in per.values()),'introduced':sum(v['evaluation']['introduced'] for v in per.values()),'mean_video_internal_map':{k:sum(v['evaluation']['temporal_detection'][k]['mean_map'] for v in per.values())/len(per) for k in ('reference','candidate')}}
            aggregate['summary_comparison']={}
            for k in ('reference_confidence','reference_diverse_motion','candidate_diverse_motion'):
                ss=[v['summaries'][k] for v in per.values()];cc=[v['evaluation']['summary_annotation_coverage'][k] for v in per.values()]
                aggregate['summary_comparison'][k]={'total_target_seconds':sum(x['target_seconds'] for x in ss),'total_selected_seconds':sum(x['selected_seconds'] for x in ss),'videos_filled_within_one_second':sum(x['budget_filled_within_one_second'] for x in ss),'mean_distinct_predicted_pairs':sum(x['distinct_pairs'] for x in ss)/len(ss),'annotations_half_covered':sum(x['annotations_half_covered'] for x in cc),'annotation_count':sum(x['annotation_count'] for x in cc),'mean_video_annotation_instance_duration_coverage':sum(x['annotation_instance_duration_coverage'] for x in cc)/len(cc),'human_summary_f1':None}
            report={'status':'TRAIN_DENSE_INTERACTION_PROXY_COMPLETE_NO_PROMOTION','plan_sha256':canonical_sha(plan),'per_video':per,'aggregate':aggregate,'actual_hand_detection':False,'independent_test':False,'weights_updated':False,'development_labels_scored':False,'automatic_promotion':False,'limitations':['Grayscale lower-region change is a motion proxy, not hand/object detection; camera motion and lighting can confound it.','Temporal continuity candidate is exploratory; scores are uncalibrated.','One-second grid cells are approximate boundaries; internal per-video macro AP is not official EPIC mAP.','Annotation duration coverage is not human highlight agreement. Original cohort already inspected.','Summary selector uses uncalibrated recognition, diversity, temporal spread and motion, not learned semantic importance.']}
            write_json(work/'report.json',report);write_json(work/'local_timeline.json',local)
            write_json(work/'publication_aggregate.json',{k:v for k,v in report.items() if k!='per_video'})
            lines=['<!doctype html><meta charset="utf-8"><title>ActionLens dense timeline</title><style>body{font:15px system-ui;max-width:1000px;margin:2em auto}td,th{padding:6px;text-align:left}table{border-collapse:collapse}td{border-bottom:1px solid #ddd}</style><h1>Dense event and summary review</h1><p>Training-only motion proxy. No detected hands or official benchmark.</p>']
            for vid,v in local.items():
                lines.append('<details><summary>'+html.escape(vid)+' — '+str(len(v['events']['candidate']))+' candidate events</summary><table><tr><th>Start</th><th>End</th><th>Verb / noun</th><th>Score</th><th>Relative motion</th></tr>')
                for e in v['events']['candidate']:lines.append(f'<tr><td>{e["start"]:.2f}</td><td>{e["end"]:.2f}</td><td>{e["verb_class"]} / {e["noun_class"]}</td><td>{e["confidence"]:.3f}</td><td>{e["motion"]:.3f}</td></tr>')
                lines.append('</table><h3>Selected reference diverse-motion clips</h3><p>'+html.escape(', '.join(f'{x["start"]:.2f}–{x["end"]:.2f}s' for x in v['summaries']['reference_diverse_motion']['segments']))+'</p></details>')
            (work/'review.html').write_text('\n'.join(lines),encoding='utf-8')
            (work/'SHA256SUMS.txt').write_text(''.join(f'{file_digest(f)}  {f.name}\n' for f in sorted(work.iterdir())),encoding='utf-8')
            if target.exists():require(target.is_dir() and {x.name:file_digest(x) for x in target.iterdir()}=={x.name:file_digest(x) for x in work.iterdir()},'Existing v360 report differs')
            else:require(mode=='run','Missing completed report');work.rename(target)
        return report

def render_preview(root,vid):
    """Explicit, local MP4 preview using retained recognition; never overwrite media."""
    root=root.resolve();ffmpeg,ffprobe=require_video_tools()
    with cache.acq.run_lock(root):
        target=pilot.safe_path(root,OUT);plan=read_json(root/PLAN);report=read_json(target/'report.json');require(report['plan_sha256']==canonical_sha(plan) and plan['implementation']==file_digest(Path(__file__)),'Report plan mismatch')
        expected={}
        for line in (target/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
            h,n=line.split('  ',1);require(n in ('report.json','local_timeline.json','publication_aggregate.json','review.html') and n not in expected,'Invalid manifest');expected[n]=h
        require(len(expected)==4 and all(file_digest(target/n)==h for n,h in expected.items()),'Report manifest mismatch')
        sp=read_json(root/spatial.PLAN);require(canonical_sha(sp)==stageb.FROZEN_V340==plan['spatial_plan'],'Source plan mismatch')
        entries={x['entry']['video_id']:x['entry'] for x in sp['videos']};require(vid in entries,'Video outside frozen cohort')
        e=entries[vid];media=cache.acq.paths(root,e);require(file_digest(media)==e['media_sha256'],'Media changed')
        local=read_json(target/'local_timeline.json')[vid];s=local['summaries']['reference_diverse_motion'];segments=s['segments'];duration=e['duration']
        require(local['media_sha256']==e['media_sha256'] and local['duration']==duration and segments and len(segments)<=RULE['max_segments'],'Invalid preview source')
        require(all(0<=x['start']<x['end']<=duration for x in segments) and all(a['end']<=b['start']+1e-8 for a,b in zip(segments,segments[1:])),'Invalid preview segments')
        seconds=sum(x['end']-x['start'] for x in segments);require(seconds<=.15*duration+1e-7 and abs(seconds-s['selected_seconds'])<1e-7,'Preview exceeds budget')
        dest=pilot.safe_path(root,DIR/'previews'/vid);require(not dest.exists(),'Preview already exists');dest.parent.mkdir(parents=True,exist_ok=True)
        require(shutil.disk_usage(root).free>=2*1024**3,'2 GiB reserve required')
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            work=Path(td)/vid;work.mkdir();mp4=work/'summary.mp4';encode_highlights(media,mp4,segments,ffmpeg,audio=False)
            meta=probe_video(mp4,ffprobe);require(meta.get('probe_status')=='PROBED_UNVERIFIED' and abs(meta['duration_seconds']-seconds)<=max(1.,len(segments)*.06),'Rendered duration mismatch')
            require(file_digest(media)==e['media_sha256'],'Original changed during render')
            result={'status':'LOCAL_PREVIEW_RENDERED_NOT_HUMAN_SUMMARY_VALIDATED','source_sha256':e['media_sha256'],'summary_sha256':file_digest(mp4),'planned_seconds':seconds,'actual_seconds':meta['duration_seconds'],'original_seconds':duration,'audio':False,'policy':'reference_diverse_motion'}
            write_json(work/'receipt.json',result);work.rename(dest)
        return result
