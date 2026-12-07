"""Cache-first, fixed exploratory ablations. No decoding, model inference or rendering."""
from pathlib import Path
import bisect, math, copy, time
from collections import Counter, defaultdict
import numpy as np
from . import studio_v460 as studio, studio_v440 as historical, objects_v460 as owl, recognition_v450 as old
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report,ANNOTATION_REL
from .action_eval import detection_metrics,validate_predictions
from .performance_v110 import _gt_alignment
from .epic_actions import read_actions
require=studio.require; dense=old.dense; prev=studio.prev
# Fixed before reading annotations. Not a deployment selection policy.
RULES={
 'nms_top5':(5,.85,.10,.16,0.,0.),
 'wide_objects':(20,.65,.10,.30,0.,0.),
 'active_objects':(20,.65,.10,.30,.28,0.),
 'active_temporal':(20,.65,.10,.30,.28,.08),
 'active_persistent':(20,.65,.10,.30,.28,.08),
 'wide_guarded':(20,.75,.07,.22,.20,.04),
}
ALIASES=({'cup','mug'},{'fridge','refrigerator'},{'cupboard','cabinet'},{'tap','faucet'},{'cutting board','chopping board'},{'cloth','rag'},{'stove','hob'},{'coffee maker','coffee machine'})
def norm(x): return old.sem.label(x)
def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]));v=x*y
    return v/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-v) if v else 0.
def nms(boxes,threshold=.5):
    require(0<threshold<=1,'Invalid NMS threshold');out=[]
    for b in sorted(boxes,key=lambda o:(-o['score'],o['label'],o['box'])):
        if not any(b['label']==a['label'] and iou(b['box'],a['box'])>=threshold for a in out):out.append(b)
    return out

def proximity(box,hands):
    # Geometric proxy only, not contact-state inference. Penalize large background boxes.
    if not hands:return 0.
    d=min(math.hypot(max(box[0]-h[k][0],0,h[k][0]-box[2]),max(box[1]-h[k][1],0,h[k][1]-box[3])) for h in hands for k in (4,8,12,16,20))
    area=(box[2]-box[0])*(box[3]-box[1]);return max(0.,1-d/.08)*max(0.,1-area/.50)

def object_features(frames,hands):
    require(len(frames)==len(hands) and all(a['time']==b['time'] for a,b in zip(frames,hands)),'Object/hand grid mismatch')
    cleaned=[nms(f['objects']) for f in frames];out=[]
    for i,(f,boxes,h) in enumerate(zip(frames,cleaned,hands)):
        features=[]
        for o in boxes:
            if o['label']=='hand':continue
            matches=sum(any(z['label']==o['label'] and iou(z['box'],o['box'])>=.2 for z in cleaned[j]) for j in (i-1,i+1) if 0<=j<len(frames) and abs(frames[j]['time']-f['time'])<=1.01)
            features.append({**o,'near':proximity(o['box'],h['hands']),'persistence':matches/2})
        out.append({'time':f['time'],'objects':features})
    return out

def audit_objects(frames,hands):
    feat=object_features(frames,hands);boxes=[o for f in frames for o in f['objects']];return {'frames':len(frames),'detections':len(boxes),'capped_frames':sum(len(f['objects'])==12 for f in frames),'thresholds':{str(t):sum(o['score']>=t for o in boxes) for t in (.2,.3,.4,.5,.6,.7)},'nms':{str(t):sum(len(nms(f['objects'],t)) for f in frames) for t in (.3,.5,.7)},'frames_with_hands':sum(bool(f['hands']) for f in hands),'frames_with_near_objects':sum(any(o['near']>0 for o in f['objects']) for f in feat),'frames_with_persistent_near_objects':sum(any(o['near']>0 and o['persistence']>0 for o in f['objects']) for f in feat),'near_object_labels':dict(Counter(o['label'] for f in feat for o in f['objects'] if o['near']>0)),'contact_validated':False}

def aliases(nouns):
    result={}
    for k,n in nouns.items():
        names={norm(n['key']),*(norm(x) for x in n.get('instances',[]))}
        for group in ALIASES:
            if names & group:names|=group
        result[k]=names
    return result

def sweep(rows,records,nouns,features):
    require(len(rows)==len(records)>0,'Missing recognition grid');names=aliases(nouns);times=[f['time'] for f in features];tops=[]
    for r,rec in zip(rows,records):
        require(rec['interval']==r['window'],'Grid mismatch');m=old.fusion.blend(old.fusion.probabilities(rec['probabilities']),old.spatial.TEMPORAL['long70']).ravel();ids=np.argsort(-m,kind='stable')[:20];top=[{'verb_class':int(k//300),'noun_class':int(k%300),'confidence':round(float(m[k]),8)} for k in ids];require(top[0]==r['reference'],'Reference parity failed');tops.append(top)
    results={};base=dense.events(rows,'reference')
    for name,(k,ratio,margin,ow,aw,tw) in RULES.items():
        out=copy.deepcopy(rows);changes=[];supported=0
        for i,(r,top) in enumerate(zip(out,tops)):
            b=top[0];r['candidate']=b
            if b['confidence']-top[1]['confidence']>margin:continue
            idx=bisect.bisect_left(times,r['center']);near=min(range(max(0,idx-1),min(len(times),idx+1)),key=lambda j:abs(times[j]-r['center'])) if times else None
            objects=features[near]['objects'] if near is not None and abs(times[near]-r['center'])<=.55 else []
            def evidence(p):
                obs=[o for o in objects if norm(o['label']) in names[p['noun_class']] and o['score']>=.2];return max([ow*o['score']+aw*o['score']*o['near']*(.5+.5*o['persistence'] if name=='active_persistent' else 1.) for o in obs]+[0.])
            def value(p):
                neighbors=[tops[j][0] for j in (i-1,i+1) if 0<=j<len(tops)];c=sum(dense.pair(p)==dense.pair(z) for z in neighbors)/2
                return math.log(max(1e-12,p['confidence']))+evidence(p)+tw*c
            opts=[p for p in top[:k] if p['confidence']>=ratio*b['confidence']];winner=max(opts,key=value)
            supported+=int(any(evidence(p)>0 for p in opts))
            if dense.pair(winner)!=dense.pair(b) and value(winner)>value(b)+.015:
                r['candidate']=winner;changes.append({'index':i,'center':r['center'],'reference':list(dense.pair(b)),'candidate':list(dense.pair(winner)),'evidence':evidence(winner)})
        results[name]={'events':dense.events(out,'candidate'),'changes':changes,'supported_anchors':supported}
    return base,results

def frozen(root,media,job,objects_path,owl_job,expected,out):
    """Use fresh v460 cache receipts directly, not old video audits or rendering."""
    require(not out.exists(),'Frozen output exists; use score mode or new filename');t=time.perf_counter();w=prev.job_path(root,'v460_plans',job);prev.verify(w);p=read_json(w/'plan.json');r=read_json(w/'report.json');h=file_digest(media);require(p['source_sha256']==h and p['release']=='0.46.0' and p['implementation']==studio.implementation() and canonical_sha(p)==r['plan_sha256'] and not p['base_job'],'Require fresh verified v460 plan')
    cache=prev.job_path(root,'v460_perception',p['perception_key']);ident=read_json(cache/'identity.json');require(canonical_sha(ident)[:40]==p['perception_key'] and ident['media_sha256']==h and ident['implementation']==studio.perception.implementation() and file_digest(cache/'complete.json')==p['perception_receipt_sha256'],'Perception identity mismatch');require(ident['detector']['mode']!='disabled','Existing hand detections required');records,m,hands=studio.perception.verify_data(cache,ident);verbs,nouns=prev.vocabulary(root,ident);require(hands==read_json(w/'sampled_frames.json')['frames'],'Hand lineage mismatch')
    ow=prev.job_path(root,'v440_plans',owl_job);prev.verify(ow);op=read_json(ow/'plan.json');require(op['source_sha256']==h and op['implementation']==historical.implementation(),'OWL source plan mismatch');require(file_digest(objects_path)==expected,'Explicit object report SHA required');o=read_json(objects_path);require(o['source_sha256']==h and o['plan_sha256']==canonical_sha(op) and o['model_identity']=={'model_id':owl.pinned.MODEL,'revision':owl.pinned.REV,'weight_sha256':owl.pinned.WEIGHT_SHA} and o['frames_sha256']==canonical_sha(o['frames']) and o['times']==[f['time'] for f in hands],'Object identity mismatch');require(o['implementation']=={x.name:file_digest(x) for x in map(Path,(owl.__file__,owl.owl.__file__,owl.pinned.__file__))},'Object implementation mismatch');[owl.validate_row(f,t) for f,t in zip(o['frames'],o['times'])]
    rows=dense.dense_rows(records,ident['duration'],m['compensated']);base,variants=sweep(rows,records,nouns,object_features(o['frames'],hands));require(base==r['reference_events'],'Fresh reference event mismatch');require(file_digest(objects_path)==expected and file_digest(cache/'complete.json')==p['perception_receipt_sha256'],'Inputs changed');result={'status':'V470_FROZEN_DEVELOPMENT_NOT_SCORED','source_sha256':h,'video_id':media.stem.upper(),'duration':ident['duration'],'plan_sha256':canonical_sha(p),'objects_sha256':expected,'recognition_cache_sha256':file_digest(cache/'recognition_cache.json'),'implementation':file_digest(Path(__file__)),'rules':RULES,'anchors':len(rows),'reference_events':base,'variants':variants,'object_diagnostics':audit_objects(o['frames'],hands),'gpu_inference_calls':0,'video_decodes':0,'video_encodes':0,'automatic_promotion':False,'elapsed_seconds':time.perf_counter()-t};write_report(out,result);return {k:v for k,v in result.items() if k not in ('variants','reference_events')}|{'variants':{k:{'changes':len(v['changes']),'supported_anchors':v['supported_anchors']} for k,v in variants.items()},'frozen_sha256':file_digest(out)}

def classification(truth,pred):
    require(len(truth)==len(pred)>0,'Empty classification');tp=Counter(a for a,b in zip(truth,pred) if a==b);gt=Counter(truth);pr=Counter(pred);classes=sorted(set(gt)|set(pr));p=[tp[k]/pr[k] if pr[k] else 0. for k in classes];r=[tp[k]/gt[k] if gt[k] else 0. for k in classes];return {'accuracy':sum(tp.values())/len(truth),'macro_precision':sum(p)/len(p),'macro_recall':sum(r)/len(r),'macro_f1':sum(2*a*b/(a+b) if a+b else 0 for a,b in zip(p,r))/len(p),'classes_union':len(classes)}

def score(root,path,expected,out):
    require(not out.exists() and file_digest(path)==expected,'Frozen SHA mismatch or existing output');f=read_json(path);require(f['status']=='V470_FROZEN_DEVELOPMENT_NOT_SCORED' and f['implementation']==file_digest(Path(__file__)) and canonical_sha(f['rules'])==canonical_sha(RULES),'Frozen version mismatch');w=root/'reports/v450/experiment';prev.verify(w);plan=read_json(w/'plan.json');vid=f['video_id'];require(plan['media_hashes'].get(vid)==f['source_sha256'],'Only existing development cohort supported');ann=root/ANNOTATION_REL;require(file_digest(ann)==plan['annotation_sha256'],'Annotations changed');gt=read_actions(ann,vid);d=f['duration'];eligible=[]
    for a,b in dense.cache.grid(d,1.):
        g,_=_gt_alignment({'window_start':a,'window_end':b},gt)
        if g is not None:eligible.append(((a+b)/2,(g.verb_class,g.noun_class)))
    require(eligible,'No annotations aligned');truth=[x[1] for x in eligible];results={};baseline=None
    for name,ev in {'reference':f['reference_events'],**{k:v['events'] for k,v in f['variants'].items()}}.items():
        require(ev and ev[0]['start']==0 and abs(ev[-1]['end']-d)<1e-6 and all(abs(a['end']-b['start'])<1e-6 for a,b in zip(ev,ev[1:])),'Event partition mismatch');ends=[e['end'] for e in ev];pred=[dense.pair(ev[bisect.bisect_right(ends,t)]) for t,_ in eligible];correct=[a==b for a,b in zip(truth,pred)];baseline=correct if baseline is None else baseline;metrics=detection_metrics(gt,validate_predictions(ev,video_id=vid,duration=d));results[name]={'correct':sum(correct),'corrected':sum(b and not a for a,b in zip(baseline,correct)),'introduced':sum(a and not b for a,b in zip(baseline,correct)),'action':classification(truth,pred),'verb':classification([x[0] for x in truth],[x[0] for x in pred]),'noun':classification([x[1] for x in truth],[x[1] for x in pred]),'internal_map':metrics['mean_map'],'temporal_thresholds':metrics['threshold_metrics']}
    require(file_digest(path)==expected and file_digest(ann)==plan['annotation_sha256'],'Scoring input changed');result={'status':'V470_DEVELOPMENT_DIAGNOSTIC_NO_PROMOTION','frozen_sha256':expected,'annotation_sha256':plan['annotation_sha256'],'eligible':len(eligible),'variants':results,'independent_test':False,'automatic_promotion':False,'limitations':'Macro metrics over union of predicted and true classes; ambiguous and unannotated anchors excluded; internal temporal mAP not official. This previously inspected video cannot establish generalization.'};write_report(out,result);return result
