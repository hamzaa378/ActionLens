"""Conservative experimental evidence fusion and ablations; never mutates summary plans."""
import copy,math
from . import recognition_v450 as old,studio_v460 as studio,studio_v440 as historical,semantics_v440 as sem,objects_v460 as obj
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
require=studio.require;dense=old.dense

def refine(rows,records,nouns,frames=(),temporal=True,objects=True):
    require(len(rows)==len(records)>0,'Grid mismatch');out=copy.deepcopy(rows);changes=[];support_count=0
    # Per-anchor immutable original probabilities and immediate-neighbor consensus.
    for i,(r,rec) in enumerate(zip(out,records)):
        top=old.fusion.top5(old.fusion.blend(old.fusion.probabilities(rec['probabilities']),old.spatial.TEMPORAL['long70']));base=top[0];require(rec['interval']==r['window'] and dense.pair(base)==dense.pair(r['reference']),'Reference mismatch');r['candidate']=base;r['changed']=False
        if base['confidence']-top[1]['confidence']>.10:continue
        neighbors=[rows[j]['reference'] for j in (i-1,i+1) if 0<=j<len(rows)];f=old.nearest(frames,r['center']) if frames and objects else None;boxes=f['objects'] if f and abs(f['time']-r['center'])<=.55 else []
        def evidence(p):
            n=nouns[p['noun_class']];aliases={old.sem.label(n['key']),*[old.sem.label(x) for x in n.get('instances',[])]};return max([o['score'] for o in boxes if old.sem.label(o['label']) in aliases and o['score']>=.30]+[0.])
        def consensus(p):return float(temporal and len(neighbors)==2 and all(dense.pair(n)==dense.pair(p) for n in neighbors))
        # Strong reference margins untouched. Object evidence cannot fabricate a label.
        def value(p):return math.log(max(1e-12,p['confidence']))+.08*consensus(p)+.16*evidence(p)
        opts=[p for p in top if p['confidence']>=.85*base['confidence']];winner=max(opts,key=value)
        if evidence(winner)>0:support_count+=1
        if dense.pair(winner)!=dense.pair(base) and value(winner)>value(base)+.015:
            r['candidate']=winner;r['changed']=True;changes.append({'index':i,'center':r['center'],'reference':dense.pair(base),'candidate':dense.pair(winner),'object_support':evidence(winner),'neighbor_consensus':consensus(winner)})
    return out,changes,support_count

def run(root,media,job,version,object_path,expected_sha,out):
    adapter=studio if version=='v460' else historical;_,p,r,frames=adapter.audit_plan(root,media,job);require(not out.exists(),'Output exists')
    if p['base_job']:_,base,nouns,verbs,records,frames=adapter.historical.load_base(root,media,p['base_job'])
    else:
        ident,records,m,frames,nouns,verbs=adapter.perception.load(root,media,p['perception_key']);base=adapter.perception.reconstruct(ident,records,m,frames,nouns,p['ratio'])
    _,rows=sem.analyze(base,nouns,verbs,p['ratio'],records,frames);sets={'temporal_only':([],True,False),'legacy_objects_only':(frames,False,True),'legacy_fusion':(frames,True,True)}
    if object_path:
        require(file_digest(object_path)==expected_sha,'Explicit OWL report fingerprint required');x=read_json(object_path);require(x['source_sha256']==p['source_sha256'] and x['plan_sha256']==canonical_sha(p) and x['model_identity']=={'model_id':obj.pinned.MODEL,'revision':obj.pinned.REV,'weight_sha256':obj.pinned.WEIGHT_SHA} and x['frames_sha256']==canonical_sha(x['frames']),'OWL report lineage mismatch');validtimes={f['time'] for f in frames};require(len(x['frames'])==len({f['time'] for f in x['frames']}) and all(f['time'] in validtimes for f in x['frames']),'OWL timestamps mismatch');[obj.validate_row(f,f['time']) for f in x['frames']];sets.update(owl_objects_only=(x['frames'],False,True),owl_fusion=(x['frames'],True,True))
    result={};reference=dense.events(rows,'reference')
    for name,(f,t,o) in sets.items():
        z,changes,support=refine(rows,records,nouns,f,t,o);events=dense.events(z,'candidate');result[name]={'changes':changes,'event_count':len(events),'object_supported_eligible_anchors':support,'events':events}
    require(file_digest(media)==p['source_sha256'],'Source changed');report={'status':'V460_ABLATION_PREDICTIONS_NOT_ACCURACY_VALIDATED','source_sha256':p['source_sha256'],'plan_sha256':canonical_sha(p),'objects_sha256':expected_sha if object_path else None,'implementation':file_digest(__import__('pathlib').Path(__file__)),'anchors':len(rows),'reference_events':reference,'variants':result,'automatic_promotion':False};write_report(out,report);return {**report,'reference_events':len(reference),'variants':{k:{'changed_anchors':len(v['changes']),'event_count':v['event_count'],'object_supported_eligible_anchors':v['object_supported_eligible_anchors']} for k,v in result.items()}}

def score_training(root,media,report_path,expected_sha,out):
    """Score frozen predictions only on the verified, already inspected v450 cohort."""
    from .training_cohort_v160 import ANNOTATION_REL
    from .epic_actions import read_actions
    from .performance_v110 import _gt_alignment
    from .action_eval import detection_metrics,validate_predictions
    import bisect
    require(not out.exists() and file_digest(report_path)==expected_sha,'Frozen fusion SHA required');r=read_json(report_path);require(r['status']=='V460_ABLATION_PREDICTIONS_NOT_ACCURACY_VALIDATED' and r['implementation']==file_digest(__import__('pathlib').Path(__file__)),'Fusion version mismatch');w=root/'reports/v450/experiment';studio.prev.verify(w);p=read_json(w/'plan.json');h=file_digest(media);vid=media.stem.upper();require(p['media_hashes'].get(vid)==h==r['source_sha256'],'Not a frozen training video');ann=root/ANNOTATION_REL;require(file_digest(ann)==p['annotation_sha256'],'Training annotations changed');_,fp=studio.prev.require_video_tools();duration=studio.prev.probe_video(media,fp)['duration_seconds'];gt=read_actions(ann,vid);require(gt,'No annotations');grid=dense.cache.grid(duration,1.);require(len(grid)==r['anchors'],'Grid mismatch')
    def label_at(ev,t):
        ends=[e['end'] for e in ev];i=bisect.bisect_right(ends,t);require(i<len(ev) and ev[i]['start']<=t<ev[i]['end'],'Event timeline gap');return dense.pair(ev[i])
    def validate_events(ev):
        require(ev and abs(ev[0]['start'])<1e-6 and abs(ev[-1]['end']-duration)<1e-6 and all(abs(a['end']-b['start'])<1e-6 for a,b in zip(ev,ev[1:])),'Event partition mismatch');return validate_predictions(ev,video_id=vid,duration=duration)
    base=r['reference_events'];validate_events(base);res={};eligible=[]
    for a,b in grid:
        g,_=_gt_alignment({'window_start':a,'window_end':b},gt)
        if g is not None:eligible.append(((a+b)/2,(g.verb_class,g.noun_class)))
    require(eligible,'No eligible anchors')
    for name,ev in {'reference':base,**{k:v['events'] for k,v in r['variants'].items()}}.items():
        validated=validate_events(ev);a=[label_at(base,t)==truth for t,truth in eligible];b=[label_at(ev,t)==truth for t,truth in eligible];res[name]={'correct':sum(b),'corrected':sum(y and not x for x,y in zip(a,b)),'introduced':sum(x and not y for x,y in zip(a,b)),'internal_map':detection_metrics(gt,validated)['mean_map']}
    require(file_digest(report_path)==expected_sha and file_digest(ann)==p['annotation_sha256'] and file_digest(media)==h,'Inputs changed');result={'status':'V460_TRAIN_FUSION_DIAGNOSTIC_NO_PROMOTION','video_id':vid,'eligible':len(eligible),'fusion_sha256':expected_sha,'annotation_sha256':p['annotation_sha256'],'variants':res,'independent_test':False,'automatic_promotion':False};write_report(out,result);return result
