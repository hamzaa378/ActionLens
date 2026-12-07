"""Plan once, render selectively, resume verified variants. No policy promotion."""
from pathlib import Path
import copy,csv,math,shutil,tempfile,time
from . import intelligence_v400 as prev, semantic_activity_v410 as old, studio_v420 as v420
from . import semantics_v440 as sem, artifacts_v440 as art, perception_v460 as perception
from . import studio_v430 as historical
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
require=prev.require
POLICIES=(*historical.POLICIES,sem.POLICY)

def implementation():
    return {p.name:file_digest(p) for p in map(Path,(__file__,sem.__file__,art.__file__,v420.__file__,perception.__file__))}

def load_base(root,media,base_job):
    prev.audit(root,media,base_job);b=prev.job_path(root,'v400',base_job);p=read_json(b/'plan.json');r=read_json(b/'report.json');older=prev.job_path(root,'v390',p['base_job']);identity=read_json(older/'plan.json')['identity'];verbs,nouns=prev.vocabulary(root,identity);records=read_json(older/'recognition_cache.json')['records'];frames=read_json(older/'detection_cache.json')['frames'] if r['detector_enabled'] else [{'time':i,'hands':[],'objects':[]} for i in range(math.ceil(r['duration']))];return b,r,nouns,verbs,records,frames

def search_events(r,verbs,nouns):
    return [{**e,'action':perception.custom.label(e,verbs,nouns)} for e in r['recognition_events']]

def review(media,r,receipts,p,frames):
    h=old.review(media,r,receipts,p,[{'time':f['time'],'hands':f['hands']} for f in frames]).replace('v0.41','v0.46')
    h=h.replace('</section><section><h2>Rendered variants</h2>','<p><button id="preview">Play selected policy intervals</button><button id="stopPreview">Stop interval preview</button> <span id="previewState"></span></p></section><section><h2>Rendered variants</h2>',1)
    js=""";let preview=null;const ps=document.getElementById('previewState');function advancePreview(){if(!preview)return;const x=preview.clips[preview.i];if(video.currentTime>=x.end-.04){preview.i++;if(preview.i>=preview.clips.length){video.pause();preview=null;ps.textContent='Preview complete';return;}video.currentTime=preview.clips[preview.i].start;ps.textContent='Clip '+(preview.i+1)+' / '+preview.clips.length;}}video.addEventListener('timeupdate',advancePreview);document.getElementById('preview').onclick=()=>{const c=D.plans[policy.value];if(!c||!c.length)return;preview={clips:c,i:0};video.currentTime=c[0].start;ps.textContent='Clip 1 / '+c.length;video.play().catch(()=>{preview=null;ps.textContent='Playback blocked';});};document.getElementById('stopPreview').onclick=()=>{preview=null;video.pause();ps.textContent='Preview stopped';};"""
    h=h.replace('</script>',js+'</script>')
    import html
    events=r.get('search_events',[]);rows=''.join(f'<tr><td><button onclick="seek({e["start"]})">{e["start"]:.2f}</button></td><td>{e["end"]:.2f}</td><td>{html.escape(e["action"])}</td><td>{e["confidence"]:.3f}</td></tr>' for e in events)
    section='<section><h2>Search predicted actions</h2><input id="actionSearch" placeholder="Verb or object"><table><thead><tr><th>Start</th><th>End</th><th>Action</th><th>Score</th></tr></thead><tbody id="actionRows">'+rows+'</tbody></table></section>'
    h=h.replace('<script>const D=',section+'<script>const D=',1).replace('</script>',";document.getElementById('actionSearch').oninput=e=>{for(const r of document.querySelectorAll('#actionRows tr'))r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase());};</script>",1)
    return h.replace('<h2>Rendered variants</h2>','<h2>Rendered variants</h2><p>Plan preview only until rendered. Reference remains the default; verb_task and hybrid_task are experimental.</p>' if not receipts else '<h2>Rendered variants</h2><p>Only requested variants are rendered. Reference remains the default.</p>')

def prepare(root,media,base_job,job,ratio=.15,device='auto',enabled=True,certificate=None,certificate_sha=None):
    require(not base_job or not certificate,'Certificate only for fresh perception');require(bool(certificate)==bool(certificate_sha),'Certificate and digest required together');root=root.resolve();media=media.resolve();dest=prev.job_path(root,'v460_plans',job);dest.parent.mkdir(parents=True,exist_ok=True);require(.05<=ratio<=.30,'Ratio must be 5–30%')
    with prev.old.lock(dest.with_suffix('.lock')):
        if dest.exists():
            result,p,_,_=audit_plan(root,media,job);require(p.get('base_job')==base_job and p['ratio']==ratio and p.get('certificate_sha256')==certificate_sha,'Existing plan differs');return result
        if base_job:
            b,base,nouns,verbs,records,frames=historical.load_base(root,media,base_job);lineage={'base_job':base_job,'base_manifest':prev.verify(b),'perception_key':None};stats={'historical_base':True,'intermediate_mp4_encodes':0}
        else:
            key,identity,records,m,frames,nouns,verbs,stats=perception.prepare(root,media,device,enabled,certificate,certificate_sha);base=perception.reconstruct(identity,records,m,frames,nouns,ratio);lineage={'base_job':None,'perception_key':key,'perception_receipt_sha256':file_digest(prev.job_path(root,'v460_perception',key)/'complete.json')}
        r,_=sem.analyze(base,nouns,verbs,ratio,records,frames);r['search_events']=search_events(r,verbs,nouns);p={'release':'0.46.0','source_sha256':file_digest(media),'ratio':ratio,'implementation':implementation(),'automatic_promotion':False,'certificate_sha256':certificate_sha,**lineage};r.update(status='V460_PLAN_COMPLETE_NOT_ACCURACY_VALIDATED',plan_sha256=canonical_sha(p))
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            w=Path(td)/'plan';w.mkdir();write_report(w/'plan.json',p);write_report(w/'report.json',r);write_report(w/'sampled_frames.json',{'frames':frames});write_report(w/'perception_performance.json',stats);(w/'review.html').write_text(review(media,r,{},p,frames),encoding='utf-8');prev.manifest(w);require(file_digest(media)==p['source_sha256'],'Source changed');w.rename(dest)
    print('V460 plan ready — no intermediate MP4 encoding',flush=True);return audit_plan(root,media,job)[0]

def audit_plan(root,media,job):
    w=prev.job_path(root,'v460_plans',job);prev.verify(w);p=read_json(w/'plan.json');r=read_json(w/'report.json');require(p['implementation']==implementation() and p['release']=='0.46.0' and canonical_sha(p)==r['plan_sha256'] and file_digest(media)==p['source_sha256'],'Frozen plan mismatch')
    if p['base_job']:
        b,base,nouns,verbs,records,frames=historical.load_base(root,media,p['base_job']);require(prev.verify(b)==p['base_manifest'],'Historical base changed')
    else:
        key=p['perception_key'];require(file_digest(prev.job_path(root,'v460_perception',key)/'complete.json')==p['perception_receipt_sha256'],'Perception receipt changed');identity,records,m,frames,nouns,verbs=perception.load(root,media,key);base=perception.reconstruct(identity,records,m,frames,nouns,p['ratio'])
    require(read_json(w/'sampled_frames.json')['frames']==frames,'Frame lineage mismatch');rebuilt,_=sem.analyze(base,nouns,verbs,p['ratio'],records,frames);rebuilt['search_events']=search_events(rebuilt,verbs,nouns);require(all(canonical_sha(r[k])==canonical_sha(x) for k,x in rebuilt.items()),'Plan replay mismatch');return ({'status':'V460_PLAN_REPLAY_PASS','plan_sha256':r['plan_sha256'],'policies':r['common_reference_metrics'],'recognition_changes':len(r['recognition_changes']),'chapter_consolidations':len(r['chapter_consolidations']),'boundary_adjustments':len(r['boundary_adjustments_v440']),'perception':read_json(w/'perception_performance.json')},p,r,frames)

def render(root,media,job,policies=('reference',),force=False):
    root=root.resolve();media=media.resolve();t0=time.perf_counter();require(policies and len(set(policies))==len(policies) and set(policies)<=set(POLICIES),'Invalid policies');_,p,r,frames=audit_plan(root,media,job);d=r['duration'];ratio=p['ratio'];source=p['source_sha256'];ffmpeg,ffprobe=prev.require_video_tools();audio=prev.probe_video(media,ffprobe)['has_audio'];dest=prev.job_path(root,'v460',job);work=prev.job_path(root,'v460_work',job);dest.parent.mkdir(parents=True,exist_ok=True);work.parent.mkdir(parents=True,exist_ok=True)
    with prev.old.lock(dest.with_suffix('.lock')):
        require(not dest.exists(),'Final output exists; audit or choose another job');require(shutil.disk_usage(dest.parent).free>=2*1024**3,'2 GiB reserve required');work.mkdir(exist_ok=True)
        finalplan={**p,'planning_job':job,'planning_manifest':prev.verify(prev.job_path(root,'v460_plans',job)),'render_policies':list(policies),'force_render':force};ph=canonical_sha(finalplan);jpath=work/'journal.json'
        if jpath.exists():require(read_json(jpath)==finalplan,'Resume configuration changed')
        else:write_report(jpath,finalplan)
        idx=art.scan(root,source,ratio) if not force else {'entries':{},'skipped':[]};
        if not force:art.persist_index(root,idx)
        audited={};local={};receipts={};details={};rejected=[]
        for i,n in enumerate(policies,1):
            t=time.perf_counter();s=r['plans'][n]['segments'];old.validate_edit(s,d,ratio);k=art.key(source,ratio,s);part=work/n;operation='encode'
            if part.exists():
                prev.verify(part);meta=read_json(part/'checkpoint.json');require(meta['plan_sha256']==ph and meta['policy']==n,'Resume checkpoint mismatch');rc=read_json(part/'receipt.json');art.receipt_check(part/'summary.mp4',rc,s,d,ratio,source,audio,ffprobe);operation='resume'
            else:
                with tempfile.TemporaryDirectory(dir=work) as td:
                    stage=Path(td)/'part';stage.mkdir();out=stage/'summary.mp4';rc=None
                    if not force and k in local:
                        pn,pr,ps=local[k];art.receipt_check(pn,pr,ps,d,ratio,source,audio,ffprobe);shutil.copyfile(pn,out);rc={**pr,'segments_sha256':canonical_sha(s),'planned_seconds':sum(x['end']-x['start'] for x in s)};art.receipt_check(out,rc,s,d,ratio,source,audio,ffprobe);operation='same_job'
                    if not force and rc is None:
                        for item in idx['entries'].get(k,[]):
                            try:
                                rc=art.copy_candidate(root,media,out,s,d,ratio,source,audio,ffprobe,item,audited);operation=f"{item['version']}:{item['job']}:{item['policy']}";break
                            except (ValueError,KeyError,TypeError,OSError) as e:
                                rejected.append({'candidate':item,'reason':str(e)[:200]});out.unlink(missing_ok=True)
                    if rc is None:print(f'V460 [{i}/{len(policies)}] encode {n}',flush=True);rc=prev.render(media,out,s,d,ratio,ffmpeg,ffprobe)
                    art.receipt_check(out,rc,s,d,ratio,source,audio,ffprobe);write_report(stage/'receipt.json',rc);write_report(stage/'checkpoint.json',{'plan_sha256':ph,'policy':n});prev.manifest(stage);stage.rename(part)
            local[k]=(part/'summary.mp4',rc,s);receipts[n]=rc;details[n]={'operation':operation,'elapsed_seconds':round(time.perf_counter()-t,6)};print(f'V460 [{i}/{len(policies)}] {n}: {operation}',flush=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            w=Path(td)/'job';w.mkdir()
            for n,rc in receipts.items():
                shutil.copyfile(work/n/'summary.mp4',w/(n+'.mp4'));art.receipt_check(w/(n+'.mp4'),rc,r['plans'][n]['segments'],d,ratio,source,audio,ffprobe)
            r=copy.deepcopy(r);r.update(status='V460_RENDERED_NOT_ACCURACY_VALIDATED',plan_sha256=ph);write_report(w/'plan.json',finalplan);write_report(w/'report.json',r);write_report(w/'receipts.json',receipts);write_report(w/'sampled_frames.json',{'frames':frames});write_report(w/'performance.json',{'variants':details,'encoded_count':sum(x['operation']=='encode' for x in details.values()),'rejected_candidates':rejected,'index_skipped':idx['skipped'],'elapsed_before_final_audit':round(time.perf_counter()-t0,6)});(w/'review.html').write_text(review(media,r,receipts,finalplan,frames),encoding='utf-8')
            with (w/'activities.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=['id','start','end','group','dominant_action','mean_score','distinct_pairs']);writer.writeheader();writer.writerows(r['activities'])
            require(file_digest(media)==source and prev.verify(prev.job_path(root,'v460_plans',job))==finalplan['planning_manifest'],'Inputs changed');prev.manifest(w);w.rename(dest)
    return audit(root,media,job)

def audit(root,media,job):
    w=prev.job_path(root,'v460',job);prev.verify(w);p=read_json(w/'plan.json');r=read_json(w/'report.json');require(p['planning_job']==job and p['planning_manifest']==prev.verify(prev.job_path(root,'v460_plans',job)) and r['plan_sha256']==canonical_sha(p),'Rendered lineage mismatch');_,pp,rr,frames=audit_plan(root,media,job);require(all(p[k]==x for k,x in pp.items()) and all(r[k]==x for k,x in rr.items() if k not in ('status','plan_sha256')) and read_json(w/'sampled_frames.json')['frames']==frames,'Rendered plan mismatch');receipts=read_json(w/'receipts.json');require(set(receipts)==set(p['render_policies']),'Missing policy');_,ffprobe=prev.require_video_tools();audio=prev.probe_video(media,ffprobe)['has_audio']
    for n,rc in receipts.items():art.receipt_check(w/(n+'.mp4'),rc,r['plans'][n]['segments'],r['duration'],p['ratio'],p['source_sha256'],audio,ffprobe)
    return {'status':'V460_INTEGRITY_PASS_NOT_ACCURACY_VALIDATED','rendered':{n:x['actual_seconds'] for n,x in receipts.items()},'recognition_changes':len(r['recognition_changes']),'performance':read_json(w/'performance.json')}

def edit(root,media,job,edit_file,output):
    # Both plan-only and rendered review pages can export edits; check their distinct lineage.
    e=read_json(edit_file);final=prev.job_path(root,'v460',job);planned=prev.job_path(root,'v460_plans',job)
    if final.exists() and e.get('plan_sha256')==canonical_sha(read_json(final/'plan.json')):audit(root,media,job);w=final
    else:audit_plan(root,media,job);w=planned
    p=read_json(w/'plan.json');r=read_json(w/'report.json');require(e.get('schema')=='actionlens-edit-v1' and e.get('plan_sha256')==canonical_sha(p),'Edit lineage mismatch');s=old.validate_edit(e['segments'],r['duration'],p['ratio']);dest=prev.job_path(root,'v460_edits',output);dest.parent.mkdir(parents=True,exist_ok=True);ffmpeg,ffprobe=prev.require_video_tools()
    with prev.old.lock(dest.with_suffix('.lock')):
        require(not dest.exists(),'Edit exists')
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            stage=Path(td)/'edit';stage.mkdir();rc=prev.render(media,stage/'edited.mp4',s,r['duration'],p['ratio'],ffmpeg,ffprobe);write_report(stage/'receipt.json',rc);write_report(stage/'edit.json',e);prev.manifest(stage);stage.rename(dest)
    return rc
