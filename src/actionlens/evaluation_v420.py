"""Frozen local evaluation adapters. These do not implement official challenge protocols."""
from pathlib import Path
import csv,math,re
from . import studio_v420 as studio, semantic_activity_v410 as old
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
from .action_eval import detection_metrics,validate_predictions
from .epic_actions import read_actions
from .interaction_timeline_v360 import require

def participants(ids):return {v.split('_')[0] for v in ids}
def metadata_ids(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);require('video_id' in (r.fieldnames or []),'Missing video IDs');out={x['video_id'] for x in r}
    require(out and all(re.fullmatch(r'P\d+_\d+',v) for v in out),'Invalid video IDs');return out

def freeze(root,spec_path,dest):
    """Use audited job predictions; no annotation labels scored until separate invocation."""
    require(not dest.exists(),'Frozen plan exists');spec=read_json(spec_path);kind=spec['kind'];require(kind in ('epic_validation','fpvsum_intervals'),'Invalid evaluation kind');items=[];seen=set();excluded=set();hashes={}
    if kind=='epic_validation':
        vocab=root/'datasets/epic_kitchens/annotations_source';train=vocab/'EPIC_100_train.csv';val=vocab/'EPIC_100_validation.csv';tr=metadata_ids(train);va=metadata_ids(val);roles=read_json(root/studio.dense.third.PLAN);excluded=participants(tr)|participants(roles['all_roles'])|{'P01'};require(not tr&va,'Train/validation video overlap');hashes={'train':file_digest(train),'validation':file_digest(val),'roles':file_digest(root/studio.dense.third.PLAN)}
        # A declaration is not independently authenticated checkpoint provenance.
        provenance=spec.get('checkpoint_provenance',{});require(provenance.get('training_participants_complete') is True and isinstance(provenance.get('training_participants'),list) and provenance['training_participants'] and provenance.get('source_document'),'Checkpoint provenance declaration required');excluded|=set(provenance['training_participants'])
    else:va=None;provenance=None
    for x in spec['videos']:
        vid=x['video_id'];require(isinstance(vid,str) and re.fullmatch(r'[A-Za-z0-9_-]{1,80}',vid) and vid not in seen,'Invalid/duplicate video ID');seen.add(vid);media=Path(x['media']).resolve();job=x['job'];studio.audit(root,media,job);w=studio.prev.job_path(root,'v420',job);p=read_json(w/'plan.json');r=read_json(w/'report.json');policy=x.get('policy','adaptive');require(policy in studio.POLICIES,'Unknown policy');base=studio.prev.job_path(root,'v400',p['base_job']);bp=read_json(base/'plan.json');older=studio.prev.job_path(root,'v390',bp['base_job']);model=read_json(older/'plan.json')['identity']['model'];
        if kind=='epic_validation':
            require(vid in va and vid.split('_')[0] not in excluded and media.stem.upper()==vid,'Not participant-disjoint official validation candidate');require(model['checkpoint_sha256']==provenance.get('checkpoint_sha256'),'Checkpoint declaration mismatch');require(not p['experimental_models'],'Independent adapter currently excludes experimental neural checkpoints')
        items.append({'video_id':vid,'job':job,'source_sha256':file_digest(media),'job_manifest':studio.prev.verify(w),'duration':r['duration'],'policy':policy,'segments':r['plans'][policy]['segments'],'reference_events':r['reference_events'],'candidate_events':r['recognition_events'],'model':model['checkpoint_sha256']})
    require(items and len({i['source_sha256'] for i in items})==len(items),'Empty or duplicate media');out={'kind':kind,'status':'FROZEN_LOCAL_EVALUATION_NOT_OFFICIAL','items':items,'metadata_hashes':hashes,'excluded_participants':sorted(excluded),'provenance_declaration':provenance,'labels_scored':False,'independent_test':False,'implementation':file_digest(Path(__file__))};dest.parent.mkdir(parents=True,exist_ok=True);write_report(dest,out);return {'status':out['status'],'videos':len(items),'plan_sha256':canonical_sha(out)}

def score(root,plan_path,expected_sha,out,truth_path=None):
    require(not out.exists(),'Evaluation output exists');p=read_json(plan_path);require(canonical_sha(p)==expected_sha and p['implementation']==file_digest(Path(__file__)) and not p['labels_scored'],'Frozen evaluation fingerprint mismatch');per={};kind=p['kind'];truth_hash=None
    if kind=='epic_validation':
        vocab=root/'datasets/epic_kitchens/annotations_source';val=vocab/'EPIC_100_validation.csv';require(file_digest(val)==p['metadata_hashes']['validation'] and file_digest(vocab/'EPIC_100_train.csv')==p['metadata_hashes']['train'] and file_digest(root/studio.dense.third.PLAN)==p['metadata_hashes']['roles'],'Metadata changed');truth_hash=file_digest(val)
    else:
        require(kind=='fpvsum_intervals' and truth_path is not None,'Normalized FPVSum intervals required');truth=read_json(truth_path);require(truth['schema']=='actionlens-fpvsum-intervals-v1' and set(truth['videos'])=={x['video_id'] for x in p['items']},'Ground truth schema or video mismatch');truth_hash=file_digest(truth_path)
    for x in p['items']:
        vid=x['video_id'];w=studio.prev.job_path(root,'v420',x['job']);require(studio.prev.verify(w)==x['job_manifest'],'Frozen job changed');d=x['duration'];s=x['segments'];old.validate_edit(s,d,read_json(w/'plan.json')['ratio'])
        if kind=='epic_validation':
            gt=read_actions(val,vid);require(gt and all(g.end<=d+.002 for g in gt),'Invalid ground truth duration');per[vid]={k:detection_metrics(gt,validate_predictions(x[k+'_events'],video_id=vid,duration=d))['mean_map'] for k in ('reference','candidate')};cov=[sum(old.sem.overlap(g.start,g.end,z['start'],z['end']) for z in s) for g in gt];per[vid].update(annotations=len(gt),annotations_half_covered=sum(c>=.5*(g.end-g.start) for c,g in zip(cov,gt)))
        else:
            t=truth['videos'][vid];require(t['source_sha256']==x['source_sha256'] and abs(t['duration']-d)<.01 and t['reviewers'],'Annotation/media mismatch');scores=[old.interval_f1(s,v,d) for v in t['reviewers'].values()];per[vid]={'reviewers':len(scores),'mean_f1':sum(z['f1'] for z in scores)/len(scores),'max_f1':max(z['f1'] for z in scores)}
    require(file_digest(val if kind=='epic_validation' else truth_path)==truth_hash,'Ground truth changed');result={'status':'LOCAL_DIAGNOSTIC_COMPLETE_NOT_OFFICIAL','kind':kind,'plan_sha256':expected_sha,'truth_sha256':truth_hash,'per_video':per,'videos':len(per),'independent_test':False,'official_score':False,'automatic_promotion':False,'limitations':'EPIC metric is internal per-video temporal mAP; FPVSum adapter requires externally verified normalized human intervals and computes duration overlap, not organizer scoring. Checkpoint provenance and dataset conversion require independent audit.'};out.parent.mkdir(parents=True,exist_ok=True);write_report(out,result);return result

def score_train_job(root,media,job,out):
    """Previously inspected training-video diagnostic only. No learned prior or new models allowed."""
    from .performance_v110 import _gt_alignment
    require(not out.exists(),'Output exists');studio.audit(root,media,job);w=studio.prev.job_path(root,'v420',job);p=read_json(w/'plan.json');r=read_json(w/'report.json');require(not p['experimental_models'] and p['training_prior_sha256'] is None,'Do not score training job with fitted prior/models');vid=media.stem.upper();require(re.fullmatch(r'P\d+_\d+',vid),'Expected EPIC video ID');b=read_json(studio.prev.job_path(root,'v400',p['base_job'])/'report.json');ann=root/'datasets/epic_kitchens/annotations_source/EPIC_100_train.csv';h=file_digest(ann);gt=read_actions(ann,vid);require(gt and all(g.end<=r['duration']+.002 for g in gt),'Training annotation mismatch');changed={x['index']:x['candidate'] for x in r['recognition_changes']};n=corrected=introduced=reference=candidate=0
    for row in b['reference_rows']:
        g,_=_gt_alignment({'window_start':row['window'][0],'window_end':row['window'][1]},gt)
        if g is None:continue
        n+=1;truth=(g.verb_class,g.noun_class);a=studio.dense.pair(row['reference'])==truth;z=studio.dense.pair(changed.get(row['index'],row['reference']))==truth;reference+=a;candidate+=z;corrected+=z and not a;introduced+=a and not z
    require(n>0 and file_digest(ann)==h,'No aligned labels or labels changed');d=r['duration'];summaries={}
    for k,x in r['plans'].items():
        cov=[sum(old.sem.overlap(g.start,g.end,s['start'],s['end']) for s in x['segments']) for g in gt];summaries[k]={'annotations_half_covered':sum(c>=.5*(g.end-g.start) for c,g in zip(cov,gt)),'annotation_count':len(gt),'mean_annotation_duration_coverage':sum(cov)/sum(g.end-g.start for g in gt),**r['common_reference_metrics'][k]}
    result={'status':'TRAIN_V420_SINGLE_VIDEO_DIAGNOSTIC_NO_PROMOTION','plan_sha256':canonical_sha(p),'annotation_sha256':h,'eligible':n,'correct':{'reference':reference,'candidate':candidate},'corrected':corrected,'introduced':introduced,'internal_map':{k:detection_metrics(gt,validate_predictions(r[k+'_events'],video_id=vid,duration=d))['mean_map'] for k in ('reference','recognition')},'summary_comparison':summaries,'independent_test':False,'automatic_promotion':False};out.parent.mkdir(parents=True,exist_ok=True);write_report(out,result);return result
