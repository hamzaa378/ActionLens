"""Exact legacy crop cache and shared-decode experiment. No approximate path is promoted."""
from pathlib import Path
import hashlib,math,subprocess,time,shutil,tempfile,os
import numpy as np
from . import epic_tsm_v080 as tsm
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
from .interaction_timeline_v360 import require

class CropCache:
    def __init__(self,folder,identity,decoder,limit_bytes=4*1024**3):
        self.folder=folder;folder.mkdir(parents=True,exist_ok=True);self.identity=identity;self.decoder=decoder;self.limit=limit_bytes;self.used=sum(p.stat().st_size for p in folder.glob('*.rgb'));self.hits=0;self.misses=0
    def get(self,a,b):
        import torch
        require(math.isfinite(a) and math.isfinite(b) and 0<=a<b,'Invalid clip')
        key=canonical_sha([self.identity,a,b]);p=self.folder/(key+'.rgb');m=p.with_suffix('.json');shape=(8,3,224,224);size=math.prod(shape)
        if m.exists():
            x=read_json(m);require(x['key']==key and p.is_file() and not p.is_symlink() and p.stat().st_size==size,'Crop cache metadata mismatch');data=p.read_bytes();require(hashlib.sha256(data).hexdigest()==x['sha256'],'Crop cache bytes changed');self.hits+=1;return torch.from_numpy(np.frombuffer(data,np.uint8).copy().reshape(shape))
        # Missing commit marker: never trust an interrupted cache write.
        x=self.decoder(a,b);require(tuple(x.shape)==shape and x.dtype==torch.uint8,'Unexpected legacy crop');self.misses+=1
        if self.used+size<=self.limit and shutil.disk_usage(self.folder).free>=2*1024**3+size:
            data=x.contiguous().cpu().numpy().tobytes()
            with tempfile.TemporaryDirectory(dir=self.folder) as td:
                tmp=Path(td)/'crop.rgb';tmp.write_bytes(data);os.replace(tmp,p)
            write_report(m,{'key':key,'sha256':hashlib.sha256(data).hexdigest()});self.used+=size
        return x

def shared_decode(media,windows,width,height,ffmpeg):
    """Experimental decode once for an overlapping group, fan out temporal filters.
    The FPS phase and seek behavior can differ; caller must compare against legacy.
    """
    import torch
    require(1<=len(windows)<=8 and all(0<=a<b for a,b in windows),'Invalid window group')
    start=min(a for a,b in windows);stop=max(b for a,b in windows);require(stop-start<=16,'Shared window span too large');w,h=tsm.center_crop_shape(width,height)
    with tempfile.TemporaryDirectory() as td:
        outs=[Path(td)/f'{i}.rgb' for i in range(len(windows))];filters=[];tags=[f'[s{i}]' for i in range(len(windows))]
        if len(windows)>1:filters.append(f'[0:v:0]split={len(windows)}'+''.join(tags))
        else:tags=['[0:v:0]']
        for i,(a,b) in enumerate(windows):filters.append(f'{tags[i]}trim=start={a-start:.9f}:end={b-start:.9f},setpts=PTS-STARTPTS,fps={8/(b-a):.9f},scale={w}:{h}:flags=bilinear,format=rgb24[o{i}]')
        cmd=[ffmpeg,'-hide_banner','-nostdin','-loglevel','error','-ss',f'{start:.5f}','-i',str(media),'-filter_complex_threads','1','-filter_complex',';'.join(filters)]
        for i,p in enumerate(outs):cmd+=['-map',f'[o{i}]','-an','-frames:v','8','-threads','1','-f','rawvideo','-pix_fmt','rgb24',str(p)]
        subprocess.run(cmd,check=True,timeout=180,capture_output=True);result=[]
        for p in outs:
            raw=p.read_bytes();require(raw and len(raw)%(w*h*3)==0 and len(raw)<=8*w*h*3,'Shared decoder incomplete');a=np.frombuffer(raw,np.uint8).reshape(-1,h,w,3);a=a[:,(h-224)//2:(h-224)//2+224,(w-224)//2:(w-224)//2+224,:];a=np.concatenate([a,np.repeat(a[-1:],8-len(a),axis=0)]);result.append(torch.from_numpy(a.copy()).permute(0,3,1,2).contiguous())
        return result

def probe(media,windows,meta,ffmpeg):
    import torch
    t=time.perf_counter();a=[tsm.decode_eight_frames(media,x,y,width=meta['width'],height=meta['height'],ffmpeg=ffmpeg) for x,y in windows];legacy=time.perf_counter()-t;t=time.perf_counter();b=shared_decode(media,windows,meta['width'],meta['height'],ffmpeg);shared=time.perf_counter()-t
    return {'windows':windows,'legacy_seconds':legacy,'shared_seconds':shared,'rgb_exact':[bool(torch.equal(x,y)) for x,y in zip(a,b)],'normalized_exact':[bool(torch.equal(tsm.normalize_rgb_frames(x,torch),tsm.normalize_rgb_frames(y,torch))) for x,y in zip(a,b)],'max_pixel_difference':[int((x.to(torch.int16)-y.to(torch.int16)).abs().max()) for x,y in zip(a,b)],'automatic_promotion':False}
