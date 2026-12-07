"""Unified opt-in experimental pipeline. Historical source and jobs are immutable."""
from pathlib import Path
import copy, csv, math, shutil, subprocess, tempfile, time
from . import render_reuse_v420 as speed
from . import semantic_activity_v410 as old, intelligence_v400 as prev, custom_video_v390 as custom, recognition_v420 as rec, domain_models_v420 as models
from . import interaction_timeline_v360 as dense
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
require=prev.require
POLICIES=('reference','event_coverage','task_aware','adaptive')
LEGACY_V420_IMPLEMENTATION='429ab8a8449d53d2f9cf799e55fd7c5adacc1d123122458492adec8c5d2c049b'
RULES={'min_confidence_fraction':.94,'min_event_fraction':.95,'min_diversity_fraction':1.,'max_run_fraction':.95}

def choose(metrics):
    """No GT inputs. Fixed non-inferiority guards on common predicted reference timeline."""
    ref=metrics['reference'];eligible=[];diagnostics={}
    for name in ('event_coverage','task_aware'):
        m=metrics[name];checks={'confidence':m['mean_confidence']>=RULES['min_confidence_fraction']*ref['mean_confidence'],'events':m['predicted_events_half_covered']>=RULES['min_event_fraction']*ref['predicted_events_half_covered'],'diversity':m['distinct_pairs']>=RULES['min_diversity_fraction']*ref['distinct_pairs'],'runs':m['continuous_runs']<=RULES['max_run_fraction']*ref['continuous_runs'],'quarters':m['covered_quarters']>=ref['covered_quarters'],'budget':m['unused_seconds']<=1.0};diagnostics[name]=checks
        if all(checks.values()):eligible.append(name)
    winner=max(eligible,key=lambda n:(metrics[n]['predicted_events_half_covered'],metrics[n]['distinct_pairs'],-metrics[n]['continuous_runs'],metrics[n]['mean_confidence'],n)) if eligible else 'reference'
    return {'selected':winner,'guards':diagnostics,'rules':RULES,'labels_used':False,'automatic_promotion':False}

def analyze(base,nouns,verbs,ratio,records=None,prior=None,frames=None,contact=None):
    base=copy.deepcopy(base);d=base['duration'];changes=[]
    if frames is not None:
        base['observations'],base['tracks']=prev.tracks(frames,d,base['motion'])
        if contact is not None:
            import torch
            for f,o in zip(frames,base['observations']):
                for item in o['observations']:
                    features=[rec.interaction_features(h,item['box'],item['score'],max(1,item['streak'])) for h in f['hands']]
                    with torch.inference_mode():p=max(contact(torch.tensor(features,dtype=torch.float32,device=next(contact.parameters()).device)).sigmoid().flatten().tolist()) if features else 0.
                    item['experimental_contact_score']=p;item['support']=round(item['support']*p,8)
    if records is not None:
        rows,changes=rec.rerank(records,base['rows'],nouns,base['observations'],prior);base['rows']=rows
    # Always regenerate the candidate from current rows; preserve historical reference.
    # Derive exact semantic support from the selected predicted noun, never equate proximity with contact.
    for row in base['rows']:
        o=prev.nearest(base['observations'],row['center']) if base['observations'] else None
        noun=nouns[row['candidate']['noun_class']];aliases={old.sem.label(noun['key']),*[old.sem.label(x) for x in noun.get('instances',[])]}
        row['interaction']=max([x['support'] for x in o['observations'] if old.sem.label(x['label']) in aliases]+[0.]) if o and abs(o['time']-row['center'])<=1.1 else 0.
    base['plans']['event_coverage']=prev.optimize(prev.cells_from(base['rows']),d,ratio,'event_coverage')
    r=old.analyze(base,nouns,verbs,ratio)
    # Historical reference plans include labels/importance fields. Normalize exported edit intervals.
    for p in r['plans'].values():p['segments']=[{'start':x['start'],'end':x['end']} for x in p['segments']]
    decision=choose(r['common_reference_metrics']);winner=decision['selected'];r['plans']['adaptive']=copy.deepcopy(r['plans'][winner]);r['common_reference_metrics']['adaptive']=copy.deepcopy(r['common_reference_metrics'][winner]);r.update(adaptive_decision=decision,recognition_changes=changes,recognition_events=dense.events(base['rows'],'candidate'),reference_events=base['reference_events'],limitations=r['limitations']+['v420 adaptive guards use predicted proxies only. Candidate recognition scores are not calibrated. Optional trained models are experimental.']);return r

def domain_frames(media,frames,duration,net,classes,device,ffmpeg):
    import torch,numpy as np
    proc=subprocess.Popen([ffmpeg,'-nostdin','-v','error','-i',str(media),'-an','-vf','fps=1:start_time=0:round=up,scale=640:360','-frames:v',str(math.ceil(duration)),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'],stdout=subprocess.PIPE)
    out=[]
    try:
        while True:
            b=proc.stdout.read(640*360*3)
            if not b:break
            require(len(b)==640*360*3 and len(out)<len(frames),'Domain frame grid mismatch');i=len(out);x=torch.from_numpy(np.frombuffer(b,dtype=np.uint8).copy().reshape(360,640,3)).permute(2,0,1).float().div(255).to(device);out.append({'time':i,'hands':frames[i]['hands'],'objects':models.predict_image(net,x,classes)})
        require(proc.wait(timeout=30)==0 and len(out)==len(frames),'Domain decoding failed')
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
        proc.stdout.close()
    return out

def prior_from_train(root):
    from .epic_actions import read_actions
    from .training_cohort_v160 import ANNOTATION_REL
    p=root/ANNOTATION_REL;require(p.name=='EPIC_100_train.csv','Expected train CSV');h=file_digest(p);prior=rec.fit_compatibility(read_actions(p));require(file_digest(p)==h,'Training annotations changed');return prior,h

def build(root,media,base_job,job,ratio=.15,policies=('reference','adaptive'),device='cpu',domain=None,contact=None,use_prior=False,reuse_render=True):
    started=time.perf_counter();root=root.resolve();media=media.resolve();require(policies and len(set(policies))==len(policies) and set(policies)<=set(POLICIES),'Invalid policies');prev.audit(root,media,base_job);base=prev.job_path(root,'v400',base_job);bp=read_json(base/'plan.json');br=read_json(base/'report.json');older=prev.job_path(root,'v390',bp['base_job']);identity=read_json(older/'plan.json')['identity'];verbs,nouns=prev.vocabulary(root,identity);records=read_json(older/'recognition_cache.json')['records'];d=br['duration'];frames=read_json(older/'detection_cache.json')['frames'] if br['detector_enabled'] else [{'time':i,'hands':[],'objects':[]} for i in range(math.ceil(d))];ffmpeg,ffprobe=prev.require_video_tools();prior,prior_hash=prior_from_train(root) if use_prior else (None,None);model_info={};net=None
    if domain:
        net,meta=models.load(domain,'objects',device);model_info['objects']=meta;frames=domain_frames(media,frames,d,net,meta['classes'],device,ffmpeg);del net
    contact_net=None
    if contact:contact_net,meta=models.load(contact,'interaction',device);model_info['interaction']=meta
    loaded=time.perf_counter();r=analyze(br,nouns,verbs,ratio,records,prior,frames,contact_net);analyzed=time.perf_counter();dest=prev.job_path(root,'v420',job);dest.parent.mkdir(parents=True,exist_ok=True);require(not dest.exists() and shutil.disk_usage(dest.parent).free>=2*1024**3,'Output exists or 2 GiB reserve unavailable');plan={'release':'0.42.0','base_job':base_job,'base_manifest':prev.verify(base),'source_sha256':file_digest(media),'implementation':file_digest(Path(__file__)),'recognition_implementation':file_digest(Path(rec.__file__)),'model_implementation':file_digest(Path(models.__file__)),'ratio':ratio,'render_policies':list(policies),'training_prior_sha256':prior_hash,'experimental_models':model_info,'automatic_promotion':False,'render_reuse':reuse_render,'performance_implementation':file_digest(Path(speed.__file__))}
    with custom.lock(dest.with_suffix('.lock')):
        require(not dest.exists(),'Output exists')
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            w=Path(td)/'job';w.mkdir();receipts,performance=speed.render_many(media,w,r['plans'],policies,d,ratio,ffmpeg,ffprobe,plan['source_sha256'],base,reuse_render)
            performance.update(load_and_base_audit_seconds=round(loaded-started,6),analysis_seconds=round(analyzed-loaded,6));write_report(w/'performance.json',performance)
            r.update(status='V420_CUSTOM_EXPERIMENT_NOT_ACCURACY_VALIDATED',plan_sha256=canonical_sha(plan));write_report(w/'plan.json',plan);write_report(w/'report.json',r);write_report(w/'receipts.json',receipts);write_report(w/'sampled_frames.json',{'frames':frames});(w/'review.html').write_text(old.review(media,r,receipts,plan,[{'time':f['time'],'hands':f['hands']} for f in frames]).replace('v0.41','v0.42').replace('<h2>Source and tracking</h2>', '<h2>Source and tracking</h2><p>Experimental adaptive choice: '+r['adaptive_decision']['selected']+' (not promoted).</p>'),encoding='utf-8')
            with (w/'activities.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=['id','start','end','group','dominant_action','mean_score','distinct_pairs']);writer.writeheader();writer.writerows(r['activities'])
            require(prev.verify(base)==plan['base_manifest'] and file_digest(media)==plan['source_sha256'],'Source changed');prev.manifest(w);w.rename(dest)
    t=time.perf_counter();result=audit(root,media,job);print(f'V420 timing base/load={loaded-started:.3f}s analysis={analyzed-loaded:.3f}s render={performance["render_seconds"]:.3f}s final_audit={time.perf_counter()-t:.3f}s total={time.perf_counter()-started:.3f}s',flush=True);return result

def audit(root,media,job):
    w=prev.job_path(root,'v420',job);prev.verify(w);p=read_json(w/'plan.json');r=read_json(w/'report.json');b=prev.job_path(root,'v400',p['base_job']);require(((p['implementation']==file_digest(Path(__file__)) and p.get('performance_implementation')==file_digest(Path(speed.__file__))) or (p['implementation']==LEGACY_V420_IMPLEMENTATION and 'performance_implementation' not in p)) and p['recognition_implementation']==file_digest(Path(rec.__file__)) and p['model_implementation']==file_digest(Path(models.__file__)) and canonical_sha(p)==r['plan_sha256'] and file_digest(media)==p['source_sha256'] and prev.verify(b)==p['base_manifest'],'Job lineage mismatch');prev.audit(root,media,p['base_job']);receipts=read_json(w/'receipts.json');require(set(receipts)==set(p['render_policies']),'Variant mismatch');_,ffprobe=prev.require_video_tools();base=read_json(b/'report.json');cells=prev.cells_from(base['reference_rows'],'reference');d=r['duration'];ratio=p['ratio'];require(d==base['duration'] and ratio==r['ratio'],'Duration or ratio mismatch')
    for n,s in r['plans'].items():
        old.validate_edit(s['segments'],d,ratio);require(prev.metrics(cells,s['segments'],d,ratio)==r['common_reference_metrics'][n],'Common metrics mismatch')
    require(choose(r['common_reference_metrics'])==r['adaptive_decision'] and r['plans']['adaptive']==r['plans'][r['adaptive_decision']['selected']],'Adaptive decision mismatch')
    # Replay candidate computation from the frozen cached evidence when no neural contact model is used.
    bp=read_json(b/'plan.json');older=prev.job_path(root,'v390',bp['base_job']);identity=read_json(older/'plan.json')['identity'];verbs,nouns=prev.vocabulary(root,identity);frames=read_json(w/'sampled_frames.json')['frames'];records=read_json(older/'recognition_cache.json')['records'];prior,ph=prior_from_train(root) if p['training_prior_sha256'] else (None,None);require(ph==p['training_prior_sha256'],'Training prior changed')
    if 'objects' not in p['experimental_models']:
        expected=read_json(older/'detection_cache.json')['frames'] if base['detector_enabled'] else [{'time':i,'hands':[],'objects':[]} for i in range(math.ceil(d))];require(frames==expected,'Sampled evidence mismatch')
    if 'interaction' not in p['experimental_models']:
        rebuilt=analyze(base,nouns,verbs,ratio,records,prior,frames);require(all(canonical_sha(r[k])==canonical_sha(x) for k,x in rebuilt.items()),'Candidate replay mismatch')
    for n,x in receipts.items():
        m=prev.probe_video(w/(n+'.mp4'),ffprobe);require(x['segments_sha256']==canonical_sha(r['plans'][n]['segments']) and x['summary_sha256']==file_digest(w/(n+'.mp4')) and x['source_sha256']==p['source_sha256'] and 0<x['actual_seconds']==m['duration_seconds']<=d*ratio and x['summary_has_audio']==m['has_audio'],'Render mismatch')
    return {'status':'V420_INTEGRITY_PASS_NOT_ACCURACY_VALIDATED','adaptive':r['adaptive_decision']['selected'],'recognition_changes':len(r['recognition_changes']),'rendered':{n:x['actual_seconds'] for n,x in receipts.items()},'audit_scope':'Manifest, historical lineage, common metrics, adaptive decision and media receipts; candidate replay when no contact checkpoint is used; neural inference not replayed.'}

def edit(root,media,job,edit_file,output):
    audit(root,media,job);w=prev.job_path(root,'v420',job);p=read_json(w/'plan.json');r=read_json(w/'report.json');e=read_json(edit_file);require(e.get('schema')=='actionlens-edit-v1' and e.get('plan_sha256')==canonical_sha(p),'Wrong edit lineage');segments=old.validate_edit(e['segments'],r['duration'],r['ratio']);dest=prev.job_path(root,'v420_edits',output);dest.parent.mkdir(parents=True,exist_ok=True);ffmpeg,ffprobe=prev.require_video_tools()
    with custom.lock(dest.with_suffix('.lock')):
        require(not dest.exists(),'Edit exists')
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            stage=Path(td)/'edit';stage.mkdir();receipt=prev.render(media,stage/'edited.mp4',segments,r['duration'],r['ratio'],ffmpeg,ffprobe);write_report(stage/'receipt.json',receipt);write_report(stage/'edit.json',{'schema':'actionlens-edit-v1','plan_sha256':canonical_sha(p),'segments':segments});prev.manifest(stage);stage.rename(dest)
    return {'status':'V420_EDIT_RENDERED_NOT_HUMAN_VALIDATED',**receipt}

def retrospective(root):
    w=root/'reports/v410/experiment';h=prev.verify(w);r=read_json(w/'report.json');require(canonical_sha(read_json(w/'plan.json'))==r['plan_sha256'] and r['status']=='TRAIN_V410_TASK_SUMMARY_COMPLETE_NO_PROMOTION','Wrong v410 report');keys=('mean_confidence','predicted_events_half_covered','distinct_pairs','continuous_runs','covered_quarters','unused_seconds');decisions={vid:choose({n:{k:m[k] for k in keys} for n,m in policies.items()}) for vid,policies in r['per_video'].items()};selected={vid:r['per_video'][vid][x['selected']] for vid,x in decisions.items()};out={'status':'TRAIN_V420_RETROSPECTIVE_ADAPTIVE_NOT_INDEPENDENT','source_report_sha256':h['report.json'],'decision_counts':{n:sum(x['selected']==n for x in decisions.values()) for n in POLICIES[:-1]},'per_video_decisions':decisions,'aggregate':{'annotations_half_covered':sum(m['annotations_half_covered'] for m in selected.values()),'continuous_runs':sum(m['continuous_runs'] for m in selected.values()),'mean_distinct_pairs':sum(m['distinct_pairs'] for m in selected.values())/len(selected),'mean_confidence':sum(m['mean_confidence'] for m in selected.values())/len(selected)},'automatic_promotion':False,'limitations':'Fixed proxy guards selected after inspecting this cohort historically; no independent claim. This reuses v410 plans, not v420 reranked recognition.'};dest=root/'reports/v420/retrospective.json';dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():require(read_json(dest)==out,'Retrospective replay mismatch')
    else:write_report(dest,out)
    return out
