"""Cross-job exact reuse; index is a hint, never authorization to reuse bytes."""
from pathlib import Path
import math, shutil, tempfile, time, os
from . import intelligence_v400 as prev, semantic_activity_v410 as v410, studio_v420 as v420
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
require=prev.require
VERSIONS=('v420','v410','v400','v430','v440')

def key(source,ratio,segments):
    return canonical_sha({'source_sha256':source,'ratio':ratio,'intervals':[[s['start'],s['end']] for s in segments]})

def scan(root,source,ratio):
    """Refresh metadata index; never read or copy media until a matching job is audited."""
    out={};skipped=[]
    for version in VERSIONS:
        parent=root/'outputs'/version
        if not parent.is_dir() or parent.is_symlink():continue
        for w in sorted(parent.iterdir(),reverse=True):
            if not w.is_dir() or w.is_symlink():continue
            try:
                prev.job_path(root,version,w.name)
                p=read_json(w/'plan.json')
                if p.get('source_sha256')!=source or p.get('ratio')!=ratio:continue
                r=read_json(w/'report.json');receipts=read_json(w/'receipts.json');mh=file_digest(w/'SHA256SUMS.txt')
                for n in receipts:
                    if n not in p['render_policies'] or not n.replace('_','').isalnum():raise ValueError('Invalid policy')
                    s=r['plans'][n]['segments'];k=key(source,ratio,s)
                    out.setdefault(k,[]).append({'version':version,'job':w.name,'policy':n,'manifest_sha256':mh})
            except (ValueError,KeyError,TypeError,OSError) as e:skipped.append({'version':version,'job':w.name,'reason':str(e)[:200]})
    return {'schema':'actionlens-render-index-v1','source_sha256':source,'ratio':ratio,'entries':out,'skipped':skipped}

def persist_index(root,index):
    folder=root/'reports/v440';folder.mkdir(parents=True,exist_ok=True)
    dest=folder/('render_index_'+canonical_sha([index['source_sha256'],index['ratio']])[:20]+'.json')
    with tempfile.TemporaryDirectory(dir=folder) as td:
        p=Path(td)/'index.json';write_report(p,index);os.replace(p,dest)
    return dest

def audit_historical(root,media,version,job):
    if version=='v400':return prev.audit(root,media,job)
    if version=='v410':return v410.audit(root,media,job)
    if version=='v420':return v420.audit(root,media,job)
    if version=='v430':
        from . import studio_v430
        return studio_v430.audit(root,media,job)
    if version=='v440':
        from . import studio_v440
        return studio_v440.audit(root,media,job)
    raise ValueError('Unsupported reuse version')

def receipt_check(media_file,r,segments,duration,ratio,source,audio,ffprobe):
    total=sum(s['end']-s['start'] for s in segments);budget=duration*ratio
    require(media_file.is_file() and not media_file.is_symlink() and r['source_sha256']==source and r['segments_sha256']==canonical_sha(segments),'Receipt lineage mismatch')
    require(math.isclose(r['planned_seconds'],total,abs_tol=1e-7,rel_tol=0) and math.isclose(r['target_seconds'],budget,abs_tol=1e-7,rel_tol=0) and 0<r['actual_seconds']<=budget and abs(r['actual_seconds']-total)<=max(.7,len(segments)*.06) and r['summary_has_audio']==audio,'Receipt duration/audio mismatch')
    require(file_digest(media_file)==r['summary_sha256'],'MP4 hash mismatch');m=prev.probe_video(media_file,ffprobe)
    require(m['probe_status']=='PROBED_UNVERIFIED' and m['duration_seconds']==r['actual_seconds'] and m['has_audio']==audio,'MP4 probe mismatch')

def copy_candidate(root,media,dest,segments,duration,ratio,source,audio,ffprobe,item,audited):
    v,j,n=item['version'],item['job'],item['policy'];w=prev.job_path(root,v,j);mh=item['manifest_sha256'];require(file_digest(w/'SHA256SUMS.txt')==mh,'Historical manifest changed')
    if (v,j,mh) not in audited:
        audit_historical(root,media,v,j);audited[(v,j,mh)]=prev.verify(w)
    expected=audited[(v,j,mh)];require(all(file_digest(w/x)==expected[x] for x in ('plan.json','report.json','receipts.json')),'Historical metadata changed');p=read_json(w/'plan.json');r=read_json(w/'report.json');s=r['plans'][n]['segments'];rc=read_json(w/'receipts.json')[n];require(expected[n+'.mp4']==rc['summary_sha256'],'Historical receipt differs from manifest')
    require(p['source_sha256']==source and p['ratio']==ratio and r['duration']==duration and key(source,ratio,s)==key(source,ratio,segments),'Historical exact key mismatch')
    require(file_digest(w/'SHA256SUMS.txt')==mh,'Historical manifest changed');src=w/(n+'.mp4');receipt_check(src,rc,s,duration,ratio,source,audio,ffprobe)
    shutil.copyfile(src,dest);out={**rc,'segments_sha256':canonical_sha(segments),'planned_seconds':sum(x['end']-x['start'] for x in segments),'target_seconds':duration*ratio};receipt_check(dest,out,segments,duration,ratio,source,audio,ffprobe);return out
