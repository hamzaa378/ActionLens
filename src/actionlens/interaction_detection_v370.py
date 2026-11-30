"""Frozen train-only detection and summary candidate. No label-based decisions."""
from pathlib import Path
import bisect, copy, html, json, math, shutil, subprocess, tempfile, sys
from collections import Counter
from . import interaction_timeline_v360 as old
from .training_cohort_v160 import file_digest,canonical_sha,read_json,ANNOTATION_REL,CHECKPOINT_REL
from .video_probe import probe_video
from .epic_actions import read_actions
from .video_baseline import require_video_tools,encode_highlights
R=Path('reports/v370'); ASSETS=Path('weights/v370'); ENV=Path('tools/v370_detector_env/Scripts/python.exe')
NAMES=('hand_landmarker.task','efficientdet_lite0.tflite')
V360_PLAN='ccb6f6ccf8a9fe6c44d468f01e40a536ebd56f4603b638debcdc4552006f2d68'
BASE_HASHES={
    "local_timeline.json":"76b573c2299f5786af1a99bca2a339cfd511e40490dd281fdabe596ab1f69ccb",
    "publication_aggregate.json":"6949c3b8316205c758ce65b7da3c07615465ccd6931ecd3e5e890d173dd83df2",
    "report.json":"e1c8da198338e2c9eee74ff00c460db26316204798b82b1b3ab289515085d629",
    "review.html":"aec1304367484159b14718eb0479859a3e9106edefeab7608080afa9d481a9bc"}
RULE={'max_distance':.06,'min_iou':.20,'min_persistence':2,'frame_stride':1,'max_alignment_gap':1.1,'object_score_min':.35,'summary_ratio':.15}
require=old.require

def valid_num(x):return type(x) in (int,float) and math.isfinite(x)
def unit(x):return valid_num(x) and 0<=x<=1

def validate_frames(frames,duration):
    require(isinstance(frames,list) and max(1,math.floor(duration)-1)<=len(frames)<=math.ceil(duration),'Incomplete detection sequence')
    for i,f in enumerate(frames):
        require(f['time']==i and i<duration and len(f['hands'])<=2 and len(f['objects'])<=12,'Invalid sample grid')
        for h in f['hands']:
            require(len(h)==21 and all(len(p)==2 and all(unit(q) for q in p) for p in h),'Invalid landmarks')
        for o in f['objects']:
            b=o['box'];require(isinstance(o['label'],str) and 0<len(o['label'])<=100 and unit(o['score']) and o['score']>=RULE['object_score_min'] and len(b)==4 and all(unit(x) for x in b) and b[0]<b[2] and b[1]<b[3],'Invalid object')
    return frames

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/u if u else 0.

def distance(p,b):
    # normalized by image width; y scaled for 16:9 frames
    return math.hypot(max(b[0]-p[0],0,p[0]-b[2]),.5625*max(b[1]-p[1],0,p[1]-b[3]))

def evidence(frames,duration):
    validate_frames(frames,duration);active=[];episodes=[];rows=[];next_id=0
    for f in frames:
        t=f['time'];matched=set();now=[];candidates=[];persistent_scores=[]
        for o in f['objects']:
            # Exclude person boxes; fingertips close to a box are not proof of contact.
            if o['label'].lower()=='person' or not f['hands']:continue
            d=min(distance(h[k],o['box']) for h in f['hands'] for k in (4,8,12,16,20))
            if d<=RULE['max_distance']:candidates.append((o,d))
        for o,d in sorted(candidates,key=lambda x:(x[1],-x[0]['score'],x[0]['label'],x[0]['box'])):
            possible=[a for a in active if a['id'] not in matched and a['label']==o['label'] and iou(a['box'],o['box'])>=RULE['min_iou']]
            if possible:
                a=max(possible,key=lambda a:(iou(a['box'],o['box']),-a['id']));matched.add(a['id']);track={**a,'box':o['box'],'end':min(duration,t+1),'samples':a['samples']+1}
            else:
                track={'id':next_id,'label':o['label'],'box':o['box'],'start':t,'end':min(duration,t+1),'samples':1};next_id+=1
            now.append(track)
            if track['samples']>=2:persistent_scores.append(max(0.,1-d/RULE['max_distance'])*o['score'])
        episodes.extend(a for a in active if a['id'] not in matched and a['samples']>=2)
        rows.append({'time':t,'hands':len(f['hands']),'objects':len(f['objects']),'near_objects':len(candidates),'persistent_objects':sum(a['samples']>=2 for a in now),'support':max(persistent_scores+[0.])})
        active=now
    episodes.extend(a for a in active if a['samples']>=2)
    return rows,episodes

def integrate(local,frames):
    duration=local['duration'];features,episodes=evidence(frames,duration);rows=copy.deepcopy(local['rows']);times=[x['time'] for x in features];gated=0
    for r in rows:
        j=bisect.bisect_left(times,r['center']);idx=min(range(max(0,j-1),min(len(times),j+1)),key=lambda k:abs(times[k]-r['center']));f=features[idx]
        supported=abs(f['time']-r['center'])<=RULE['max_alignment_gap'] and f['persistent_objects']>0
        # Only allow pre-existing temporal candidate where persistent proximity exists; no COCO->EPIC mapping.
        if not supported:r['candidate']=copy.deepcopy(r['reference'])
        r['changed']=old.pair(r['candidate'])!=old.pair(r['reference']);gated+=r['changed']
        r['motion']['relative_lower_change']=.1*f['support'] if supported else 0.
    ev={k:old.events(rows,k) for k in ('reference','candidate')}
    plans={'reference_diverse_motion':local['summaries']['reference_diverse_motion'],'interaction_reference':old.select_summary(ev['reference'],duration,'diverse_motion'),'interaction_gated':old.select_summary(ev['candidate'],duration,'diverse_motion')}
    return rows,ev,plans,features,episodes,gated

def verified_baseline(root):
    root=root.resolve();target=old.pilot.safe_path(root,old.OUT);plan=read_json(root/old.PLAN);require(canonical_sha(plan)==V360_PLAN,'Wrong v360 frozen plan')
    report=read_json(target/'report.json');require(report['plan_sha256']==V360_PLAN and report['status']=='TRAIN_DENSE_INTERACTION_PROXY_COMPLETE_NO_PROMOTION','Wrong baseline report')
    expected={}
    for line in (target/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        h,n=line.split('  ',1);require(n in ('report.json','local_timeline.json','publication_aggregate.json','review.html') and n not in expected,'Invalid manifest');expected[n]=h
    require(expected==BASE_HASHES and all(file_digest(target/n)==h for n,h in expected.items()),'Baseline report hash mismatch')
    sp=read_json(root/old.spatial.PLAN);require(canonical_sha(sp)==old.stageb.FROZEN_V340==plan['spatial_plan'],'Spatial plan mismatch')
    require(file_digest(root/ANNOTATION_REL)==sp['annotation_sha256'] and file_digest(root/CHECKPOINT_REL)==sp['checkpoint_sha256'],'Protected inputs changed')
    p=read_json(root/old.third.PLAN);require(canonical_sha(p)==sp['v320_plan_sha256'],'Training role plan changed')
    entries={x['entry']['video_id']:x['entry'] for x in sp['videos']};local=read_json(target/'local_timeline.json');require(set(entries)==set(local) and len(entries)==5,'Wrong cohort')
    for vid,e in entries.items():
        require(e['role']=='additional_train' and p['all_roles'][vid]=='additional_train' and local[vid]['duration']==e['duration'] and local[vid]['media_sha256']==e['media_sha256'],'Invalid cohort')
        require(file_digest(old.cache.acq.paths(root,e))==e['media_sha256'],'Media changed')
    return entries,local,expected,sp

def run(root,mode):
    root=root.resolve();require(mode in ('run','audit'),'Invalid mode');ffmpeg,_=require_video_tools()
    with old.cache.acq.run_lock(root):
        entries,local,hashes,sp=verified_baseline(root);base=old.pilot.safe_path(root,R);base.mkdir(parents=True,exist_ok=True)
        assets=[old.pilot.safe_path(root,ASSETS/n) for n in NAMES];worker=root/'scripts/detector_worker_v370.py';exe=root/ENV
        require(exe.is_file() and all(x.is_file() for x in assets),'Run detector setup first')
        env=subprocess.check_output([str(exe),'-m','pip','freeze','--all'],text=True,timeout=60).splitlines()
        plan={'baseline_manifest':hashes,'baseline_plan':V360_PLAN,'models':{n:file_digest(x) for n,x in zip(NAMES,assets)},'environment':sorted(env),'ffmpeg_version':subprocess.check_output([ffmpeg,'-version'],text=True,timeout=30).splitlines()[0],'worker':file_digest(worker),'implementation':file_digest(Path(__file__)),'rules':RULE,'automatic_promotion':False}
        pp=base/'plan.json'
        if pp.exists():require(read_json(pp)==plan,'Frozen detector plan changed')
        else:
            require(mode=='run','Missing detector plan');old.write_json(pp,plan)
        target=base/'experiment';per={};details={}
        for vid,e in sorted(entries.items()):
            path=old.pilot.safe_path(root,R/('detections_'+vid+'.json'));media=old.cache.acq.paths(root,e);identity={'plan_sha256':canonical_sha(plan),'media_sha256':e['media_sha256']}
            if path.exists():
                receipt=read_json(path);require(receipt['identity']==identity and receipt['frames_sha256']==canonical_sha(receipt['frames']),'Detection cache invalid');frames=receipt['frames']
            else:
                require(mode=='run','Missing detection cache');require(shutil.disk_usage(root).free>2*1024**3,'2 GiB free required')
                with tempfile.TemporaryDirectory(dir=base) as d:
                    out=Path(d)/'frames.json';subprocess.run([str(exe),str(worker),'--media',str(media),'--hand',str(assets[0]),'--object',str(assets[1]),'--duration',str(e['duration']),'--ffmpeg',ffmpeg,'--output',str(out)],check=True,timeout=7200)
                    frames=json.loads(out.read_text(encoding='utf-8'));validate_frames(frames,e['duration']);require(file_digest(media)==e['media_sha256'],'Media changed during detection');receipt={'identity':identity,'frames_sha256':canonical_sha(frames),'frames':frames};tmp=Path(d)/'receipt.json';old.write_json(tmp,receipt);tmp.rename(path)
            rows,ev,plans,features,episodes,gated=integrate(local[vid],frames)
            gt=read_actions(root/ANNOTATION_REL,vid);metrics=old.evaluate(rows,ev,plans,gt,vid,e['duration'])
            per[vid]={'frames':len(frames),'frames_with_hands':sum(x['hands']>0 for x in features),'frames_with_objects':sum(x['objects']>0 for x in features),'frames_with_persistent_proximity':sum(x['persistent_objects']>0 for x in features),'episodes':len(episodes),'gated_changes':gated,'evaluation':metrics,'summary_plans':{k:{a:b for a,b in s.items() if a!='segments'} for k,s in plans.items()},'detection_cache_sha256':file_digest(path)}
            details[vid]={'duration':e['duration'],'media_sha256':e['media_sha256'],'episodes':episodes,'features':features,'events':ev,'summaries':plans}
            print('V370',vid,per[vid]['frames'],'frames',len(episodes),'proximity episodes',flush=True)
        require(all(file_digest(x)==plan['models'][n] for n,x in zip(NAMES,assets)) and file_digest(root/ANNOTATION_REL)==sp['annotation_sha256'] and file_digest(root/CHECKPOINT_REL)==sp['checkpoint_sha256'],'Protected asset changed')
        aggregate={k:sum(v[k] for v in per.values()) for k in ('frames','frames_with_hands','frames_with_objects','frames_with_persistent_proximity','episodes','gated_changes')}
        aggregate.update({'eligible':sum(v['evaluation']['alignment'].get('matched',0) for v in per.values()),'correct':{k:sum(v['evaluation']['correct'][k] for v in per.values()) for k in ('reference','candidate')},'mean_video_internal_map':{k:sum(v['evaluation']['temporal_detection'][k]['mean_map'] for v in per.values())/len(per) for k in ('reference','candidate')},'summaries':{k:{'mean_distinct_pairs':sum(v['summary_plans'][k]['distinct_pairs'] for v in per.values())/len(per),'annotations_half_covered':sum(v['evaluation']['summary_annotation_coverage'][k]['annotations_half_covered'] for v in per.values()),'annotation_count':sum(v['evaluation']['summary_annotation_coverage'][k]['annotation_count'] for v in per.values()),'selected_seconds':sum(v['summary_plans'][k]['selected_seconds'] for v in per.values()),'target_seconds':sum(v['summary_plans'][k]['target_seconds'] for v in per.values()),'human_summary_f1':None} for k in next(iter(details.values()))['summaries']}})
        report={'status':'TRAIN_HAND_OBJECT_PROXIMITY_COMPLETE_NO_PROMOTION','plan_sha256':canonical_sha(plan),'per_video':per,'aggregate':aggregate,'independent_test':False,'development_labels_scored':False,'weights_updated':False,'automatic_promotion':False,'limitations':['COCO boxes do not cover all EPIC nouns; proximity is not contact or validated tracking.','One-second sampled geometry and IoU association are approximate; no camera-motion compensation.','Candidate gates existing temporal correction without semantic class mapping.','Audit replays stored detections; it does not rerun detector inference.','Training-only annotation coverage is not human summary agreement.']}
        with tempfile.TemporaryDirectory(dir=base) as d:
            work=Path(d)/'experiment';work.mkdir();old.write_json(work/'report.json',report);old.write_json(work/'local_interactions.json',details);old.write_json(work/'publication_aggregate.json',{k:v for k,v in report.items() if k!='per_video'})
            lines=['<!doctype html><meta charset=utf-8><title>ActionLens interaction review</title><h1>Detected proximity episodes (not confirmed contact)</h1>']
            for vid,v in details.items():
                lines.append('<h2>'+html.escape(vid)+'</h2><table><tr><th>Start</th><th>End</th><th>COCO object</th><th>Samples</th></tr>')
                for ep in v['episodes']:lines.append(f'<tr><td>{ep["start"]}</td><td>{ep["end"]:.2f}</td><td>{html.escape(ep["label"])}</td><td>{ep["samples"]}</td></tr>')
                lines.append('</table>')
            (work/'review.html').write_text('\n'.join(lines),encoding='utf-8');(work/'SHA256SUMS.txt').write_text(''.join(f'{file_digest(x)}  {x.name}\n' for x in sorted(work.iterdir())),encoding='utf-8')
            if target.exists():require({x.name:file_digest(x) for x in target.iterdir()}=={x.name:file_digest(x) for x in work.iterdir()},'Experiment replay mismatch')
            else:require(mode=='run','Missing experiment');work.rename(target)
        return report

def render(root,vid):
    root=root.resolve();ffmpeg,ffprobe=require_video_tools()
    with old.cache.acq.run_lock(root):
        entries,local,_,_=verified_baseline(root);require(vid in entries,'Outside frozen cohort');e=entries[vid];media=old.cache.acq.paths(root,e)
        # Audio preservation uses verified v360 reference, not an unpromoted candidate.
        s=local[vid]['summaries']['reference_diverse_motion'];segments=s['segments'];duration=e['duration'];seconds=sum(x['end']-x['start'] for x in segments)
        require(segments and len(segments)<=80 and all(0<=x['start']<x['end']<=duration for x in segments) and all(a['end']<=b['start']+1e-8 for a,b in zip(segments,segments[1:])) and seconds<=.15*duration+1e-7 and abs(seconds-s['selected_seconds'])<1e-7,'Invalid summary plan')
        dest=old.pilot.safe_path(root,R/'previews'/vid);require(not dest.exists(),'Preview already exists');dest.parent.mkdir(parents=True,exist_ok=True);require(shutil.disk_usage(root).free>2*1024**3,'2 GiB free required')
        original=probe_video(media,ffprobe);require(original['probe_status']=='PROBED_UNVERIFIED','Cannot probe source');audio=original['has_audio']
        with tempfile.TemporaryDirectory(dir=dest.parent) as d:
            work=Path(d)/vid;work.mkdir();mp4=work/'summary.mp4';encode_highlights(media,mp4,segments,ffmpeg,audio=audio);meta=probe_video(mp4,ffprobe)
            require(meta['probe_status']=='PROBED_UNVERIFIED' and meta['has_audio']==audio and abs(meta['duration_seconds']-seconds)<=max(.2,len(segments)*.06),'Audio or duration mismatch')
            require(file_digest(media)==e['media_sha256'],'Original changed');result={'status':'LOCAL_AUDIO_AWARE_PREVIEW_NOT_HUMAN_VALIDATED','source_sha256':e['media_sha256'],'summary_sha256':file_digest(mp4),'source_has_audio':audio,'summary_has_audio':meta['has_audio'],'planned_seconds':seconds,'actual_seconds':meta['duration_seconds'],'original_seconds':duration,'actual_ratio':meta['duration_seconds']/duration,'policy':'v360_reference_diverse_motion'};old.write_json(work/'receipt.json',result);work.rename(dest)
        return result
