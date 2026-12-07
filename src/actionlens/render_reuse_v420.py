"""Exact interval/ratio/source reuse. No changes to recognition or encoding settings."""
from pathlib import Path
import shutil,time,math
from . import intelligence_v400 as prev
from .training_cohort_v160 import canonical_sha,file_digest,read_json


def key(segments):
    # Preserve the exact order and values; never round or merge intervals for reuse.
    return tuple((s['start'],s['end']) for s in segments)


def render_many(media,stage,plans,policies,duration,ratio,ffmpeg,ffprobe,source_hash,base=None,reuse=True):
    """Base must already have passed prev.audit. Recheck the candidate bytes and
    receipt on every copy. A failed integrity check is fatal, not a cache miss.
    Copies are independent files, never hardlinks. Original render remains fallback.
    """
    started=time.perf_counter();src=prev.probe_video(media,ffprobe)
    prev.require(src['probe_status']=='PROBED_UNVERIFIED' and src['duration_seconds']==duration,'Invalid source metadata')
    candidates={};receipts={};details={}
    if reuse and base is not None and (base/'receipts.json').is_file():
        bp=read_json(base/'plan.json');br=read_json(base/'report.json')
        if bp.get('source_sha256')==source_hash and bp.get('ratio')==ratio and br.get('duration')==duration:
            for name,r in read_json(base/'receipts.json').items():
                s=br['plans'][name]['segments']
                candidates.setdefault(key(s),(base/(name+'.mp4'),r,s,'audited_v400:'+name))
    for name in policies:
        t=time.perf_counter();s=plans[name]['segments'];k=key(s);dest=stage/(name+'.mp4');total=sum(b-a for a,b in k);budget=duration*ratio
        prev.require(not dest.exists() and dest.resolve()!=media.resolve() and .05<=ratio<=.30 and k and total<=budget+1e-7 and all(0<=a<b<=duration for a,b in k) and all(a[1]<=b[0]+1e-8 for a,b in zip(k,k[1:])),'Invalid render intervals')
        found=candidates.get(k) if reuse else None
        if found:
            original,r,original_segments,origin=found
            prev.require(r['source_sha256']==source_hash and r['segments_sha256']==canonical_sha(original_segments) and math.isclose(r['target_seconds'],budget,rel_tol=0,abs_tol=1e-7) and math.isclose(r['planned_seconds'],total,rel_tol=0,abs_tol=1e-7) and r['summary_has_audio']==src['has_audio'] and 0<r['actual_seconds']<=budget and abs(r['actual_seconds']-total)<=max(.7,len(s)*.06),'Reuse receipt mismatch')
            prev.require(original.is_file() and not original.is_symlink() and file_digest(original)==r['summary_sha256'],'Reuse source fingerprint mismatch')
            shutil.copyfile(original,dest)
            m=prev.probe_video(dest,ffprobe)
            prev.require(file_digest(dest)==r['summary_sha256'] and m['probe_status']=='PROBED_UNVERIFIED' and m['duration_seconds']==r['actual_seconds'] and m['has_audio']==src['has_audio'],'Copied media mismatch')
            receipts[name]={**r,'segments_sha256':canonical_sha(s),'planned_seconds':total,'target_seconds':budget}
            print('V420 reuse',name,'from',origin,flush=True)
        else:
            origin='encode';print('V420 render',name,flush=True)
            receipts[name]=prev.render(media,dest,s,duration,ratio,ffmpeg,ffprobe)
        details[name]={'operation':origin,'elapsed_seconds':round(time.perf_counter()-t,6)}
        # Prefer the first newly verified local copy for subsequent aliases.
        candidates[k]=(dest,receipts[name],s,'same_job:'+name)
    return receipts,{'variants':details,'encoded_count':sum(x['operation']=='encode' for x in details.values()),'reused_count':sum(x['operation']!='encode' for x in details.values()),'render_seconds':round(time.perf_counter()-started,6),'reuse_enabled':reuse}
