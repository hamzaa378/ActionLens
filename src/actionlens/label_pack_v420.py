"""Prepare manual annotation inputs from the authenticated v370 cohort.
Detector outputs are proposals only. No pseudo-ground-truth or fabricated labels.
"""
from pathlib import Path
import math, subprocess, tempfile
from . import interaction_detection_v370 as det, semantic_summary_v380 as sem
from . import interaction_timeline_v360 as dense
from .training_cohort_v160 import canonical_sha, file_digest, read_json, write_report
from . import semantic_activity_v410 as activity
from .interaction_timeline_v360 import require

def prepare(root,dest,per_video=12):
    require(2<=per_video<=60 and not dest.exists(),'New output folder and 2–60 samples/video required');entries,_,_,_=det.verified_baseline(root);require(canonical_sha(read_json(root/det.R/'plan.json'))==sem.V370_PLAN,'Detector plan changed');sem.verify_manifest(root/det.R/'experiment',sem.HASHES);from . import intelligence_v400 as prev
    prior_dir=root/'reports/v400/experiment';prev.verify(prior_dir);prior=read_json(prior_dir/'plan.json');require(canonical_sha(prior)==read_json(prior_dir/'report.json')['plan_sha256'],'Prior plan mismatch');ffmpeg,_=det.require_video_tools();participants=sorted({v.split('_')[0] for v in entries});require(len(participants)>=3,'Need at least three participants');held=set(participants[-2:]);dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        w=Path(td)/'label_pack';w.mkdir();(w/'images').mkdir();objects=[];contact=[];proposals=[]
        for vid,e in sorted(entries.items()):
            path=root/det.R/('detections_'+vid+'.json');require(file_digest(path)==prior['cache_hashes'][vid],'Detection cache changed');c=read_json(path);require(c['identity']=={'plan_sha256':sem.V370_PLAN,'media_sha256':e['media_sha256']} and c['frames_sha256']==canonical_sha(c['frames']),'Cache lineage mismatch');frames=det.validate_frames(c['frames'],e['duration']);media=dense.cache.acq.paths(root,e);pid=vid.split('_')[0];role='validation' if pid in held else 'train';indices=sorted({min(len(frames)-1,int((i+.5)*len(frames)/per_video)) for i in range(per_video)});seen=set()
            # Use the same resize and sampling grid as the original detector.
            select='+'.join('eq(n\\,'+str(i)+')' for i in indices)
            pattern=w/'images'/(vid+'_%03d.png')
            subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(media),'-an','-vf',f'fps=1:start_time=0:round=up,scale=640:360,select={select}','-vsync','0','-frames:v',str(len(indices)),str(pattern)],check=True,timeout=600)
            for j,t in enumerate(indices,1):
                img=w/'images'/f'{vid}_{j:03d}.png';require(img.is_file(),'Missing sampled frame');rel=img.relative_to(w).as_posix();h=file_digest(img);require(h not in seen,'Duplicate sampled frame; choose another sample count');seen.add(h);f=frames[t];objects.append({'participant':pid,'split':role,'image':rel,'sha256':h,'time':t,'reviewed':False,'objects':[]});proposals.append({'image':rel,'time':t,'detector_objects':f['objects'],'hands':f['hands']});pairs=[]
                for hand in f['hands']:
                    for o in f['objects']:
                        if o['label'].lower()=='person':continue
                        distance=min(det.distance(hand[k],o['box']) for k in (4,8,12,16,20));pairs.append((distance,hand,o))
                for distance,hand,o in sorted(pairs,key=lambda p:p[0])[:3]:contact.append({'participant':pid,'split':role,'image':rel,'time':t,'hand':hand,'box':o['box'],'score':o['score'],'streak':1,'proposal_label':o['label'],'contact':None})
            require(file_digest(media)==e['media_sha256'],'Source changed')
        classes=sorted({x for xx in activity.GROUPS.values() for x in xx});write_report(w/'objects_review.json',{'schema':'actionlens-objects-v1','classes':classes,'records':objects});write_report(w/'interaction_review.json',{'schema':'actionlens-interaction-v1','records':contact});write_report(w/'proposals.json',{'records':proposals,'note':'Detector predictions only, never training labels.'});(w/'README.txt').write_text('Manual research annotation pack. Review each image, draw/enter normalized xyxy boxes for every target class, update classes if needed, set reviewed=true only after completing annotation. Empty reviewed frames mean confirmed absence. Review contact pairs using corresponding frame and hand/box geometry; true/false only for human-confirmed contact; remove uncertain records, never convert null to false automatically. Duplicate geometry samples must be removed. The participant split is fixed. Images are dataset media, do not publish this pack.\n',encoding='utf-8');w.rename(dest)
    return {'status':'MANUAL_LABEL_PACK_CREATED_NOT_TRAINING_READY','images':len(objects),'interaction_proposals':len(contact),'train_participants':sorted(set(participants)-held),'validation_participants':sorted(held)}
