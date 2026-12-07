"""Per-window legacy fingerprints; exact guarded fanout, never trust a sampled probe."""
import hashlib, math, shutil, subprocess, time, sys
from pathlib import Path
from . import decode_v450 as phase, perception_v440 as old
from .training_cohort_v160 import canonical_sha, file_digest, read_json, write_report
from . import custom_video_v390 as custom
require=old.require

def windows(duration):
    return [list(dict.fromkeys(((a,b),custom.context.centered_clip(a,b,2.),custom.context.centered_clip(a,b,1.)))) for a,b in custom.cache.grid(duration,1.)]

def fingerprint(x):
    import torch
    require(tuple(x.shape)==(8,3,224,224) and x.dtype==torch.uint8,'Unexpected RGB crop')
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()

def identity(media,meta,ff):
    import torch
    return {'source_sha256':file_digest(media),'duration':meta['duration_seconds'],'size':[meta['width'],meta['height']], 'ffmpeg_sha256':file_digest(Path(shutil.which(ff) or ff).resolve()),'ffmpeg_version':subprocess.check_output([ff,'-version'],text=True,timeout=30).splitlines()[0], 'torch':str(torch.__version__),'python':sys.version.split()[0], 'numpy':__import__('numpy').__version__, 'implementation':{p.name:file_digest(p) for p in map(Path,(__file__,phase.__file__,old.tsm.__file__,custom.__file__,custom.context.__file__,custom.cache.__file__))}}

def legacy(media,meta,ff,a,b):
    return old.tsm.decode_eight_frames(media,a,b,width=meta['width'],height=meta['height'],ffmpeg=ff)

def shared(media,meta,ff,group):
    return phase.phase_decode(media,group,meta['width'],meta['height'],ff)

def certificate(media,meta,ff,out,limit=0):
    """Resumable exhaustive per-anchor study. Partial certificates usable only for covered windows."""
    ident=identity(media,meta,ff);groups=windows(ident['duration']);require(type(limit)==int and 0<=limit<=len(groups),'Invalid group limit');count=limit or len(groups);out.parent.mkdir(parents=True,exist_ok=True)
    with custom.lock(out.with_suffix('.lock')):
        rows=[]
        if out.exists():
            saved=read_json(out);require(saved['identity']==ident and saved['rows_sha256']==canonical_sha(saved['rows']),'Certificate resume mismatch');rows=saved['rows'];validate_rows(rows,groups)
        require(len(rows)<=count,'Cannot shrink existing certificate')
        for i,group in enumerate(groups[len(rows):count],len(rows)):
            t=time.perf_counter();refs=[legacy(media,meta,ff,*x) for x in group];lt=time.perf_counter()-t;t=time.perf_counter();error=None
            try:
                xs=shared(media,meta,ff,group);require(len(xs)==len(refs),'Shared output count mismatch');got=[fingerprint(x) for x in xs]
            except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as e:
                got=[None]*len(refs);error=str(e)[:300]
            st=time.perf_counter()-t;hs=[fingerprint(x) for x in refs];rows.append({'index':i,'windows':[list(x) for x in group],'legacy_sha256':hs,'shared_sha256':got,'legacy_seconds':lt,'shared_seconds':st,'error':error});
            if (i+1)%10==0 or i+1==count:
                require(file_digest(media)==ident['source_sha256'],'Source changed');write_report(out,report(ident,rows,len(groups)));print(f'V460 decode certification {i+1}/{count}',flush=True)
        require(file_digest(media)==ident['source_sha256'],'Source changed');return report(ident,rows,len(groups))

def validate_rows(rows,groups):
    import re
    require(len(rows)<=len(groups),'Certificate longer than grid')
    for i,r in enumerate(rows):
        require(r['index']==i and r['windows']==[list(x) for x in groups[i]] and len(r['legacy_sha256'])==len(r['shared_sha256'])==len(groups[i]),'Certificate grid mismatch')
        require(all(isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h) for h in r['legacy_sha256']) and all(h is None or isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h) for h in r['shared_sha256']),'Invalid RGB fingerprint')
        require(all(math.isfinite(r[k]) and r[k]>=0 for k in ('legacy_seconds','shared_seconds')),'Invalid timing')

def report(ident,rows,total):
    n=sum(len(r['windows']) for r in rows);m=sum(a==b for r in rows for a,b in zip(r['legacy_sha256'],r['shared_sha256']));return {'status':'V460_DECODE_CERTIFICATE_NO_GLOBAL_PROMOTION','identity':ident,'rows':rows,'rows_sha256':canonical_sha(rows),'total_groups':total,'completed_groups':len(rows),'complete':len(rows)==total,'windows':n,'exact_windows':m,'legacy_seconds':sum(r['legacy_seconds'] for r in rows),'shared_seconds':sum(r['shared_seconds'] for r in rows),'automatic_promotion':False}

class Guarded:
    """Only accept accelerated crops matching recorded legacy digests, otherwise decode legacy."""
    def __init__(self,media,meta,ff,path,expected_sha):
        require(path.is_file() and file_digest(path)==expected_sha,'Explicit certificate SHA256 required');x=read_json(path);self.ident=identity(media,meta,ff);require(x['identity']==self.ident and x['rows_sha256']==canonical_sha(x['rows']),'Certificate identity mismatch');groups=windows(self.ident['duration']);validate_rows(x['rows'],groups);require(x==report(self.ident,x['rows'],len(groups)),'Certificate summary mismatch');self.lookup={};self.expected={};self.buffer={};self.media=media;self.meta=meta;self.ff=ff;self.shared_count=0;self.fallback_count=0;self.groups_attempted=0
        for r in x['rows']:
            group=tuple(tuple(w) for w in r['windows'])
            for w,h in zip(group,r['legacy_sha256']):
                require(w not in self.expected or self.expected[w]==h,'Conflicting legacy fingerprints');self.expected[w]=h;self.lookup.setdefault(w,group)
    def get(self,a,b):
        w=(a,b)
        if w not in self.buffer and w in self.lookup:
            self.buffer={};group=self.lookup[w];self.groups_attempted+=1
            try:
                xs=shared(self.media,self.meta,self.ff,group);require(len(xs)==len(group),'Shared count mismatch')
                for k,x in zip(group,xs):
                    if fingerprint(x)==self.expected[k]:self.buffer[k]=x
            except (ValueError,RuntimeError,OSError,subprocess.SubprocessError):self.buffer={}
        if w in self.buffer:
            self.shared_count+=1;return self.buffer.pop(w)
        self.fallback_count+=1;return legacy(self.media,self.meta,self.ff,a,b)
