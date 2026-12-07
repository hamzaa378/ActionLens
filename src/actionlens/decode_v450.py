"""Experimental timestamp-phase corrected fanout, compared to legacy; never promoted."""
from pathlib import Path
import numpy as np
import subprocess,tempfile,time
from . import decode_v440 as old
from .decode_v440 import tsm,require
def phase_decode(media,windows,width,height,ffmpeg):
    """Experimental decode once for an overlapping group, fan out temporal filters.
    The FPS phase and seek behavior can differ; caller must compare against legacy.
    """
    import torch
    require(1<=len(windows)<=8 and all(0<=a<b for a,b in windows),'Invalid window group')
    start=round(min(a for a,b in windows),5);stop=max(b for a,b in windows);require(stop-start<=16,'Shared window span too large');w,h=tsm.center_crop_shape(width,height)
    with tempfile.TemporaryDirectory() as td:
        outs=[Path(td)/f'{i}.rgb' for i in range(len(windows))];filters=[];tags=[f'[s{i}]' for i in range(len(windows))]
        if len(windows)>1:filters.append(f'[0:v:0]split={len(windows)}'+''.join(tags))
        else:tags=['[0:v:0]']
        for i,(a,b) in enumerate(windows):filters.append(f'{tags[i]}trim=start={max(0.,round(a,5)-start):.9f}:end={round(a,5)+round(b-a,5)-start:.9f},setpts=PTS-({round(a,5)-start:.9f})/TB,fps={8/(b-a):.9f},scale={w}:{h}:flags=bilinear,format=rgb24[o{i}]')
        cmd=[ffmpeg,'-hide_banner','-nostdin','-loglevel','error','-ss',f'{start:.5f}','-i',str(media),'-filter_complex_threads','1','-filter_complex',';'.join(filters)]
        for i,p in enumerate(outs):cmd+=['-map',f'[o{i}]','-an','-frames:v','8','-threads','1','-f','rawvideo','-pix_fmt','rgb24',str(p)]
        subprocess.run(cmd,check=True,timeout=180,capture_output=True);result=[]
        for p in outs:
            raw=p.read_bytes();require(raw and len(raw)%(w*h*3)==0 and len(raw)<=8*w*h*3,'Shared decoder incomplete');a=np.frombuffer(raw,np.uint8).reshape(-1,h,w,3);a=a[:,(h-224)//2:(h-224)//2+224,(w-224)//2:(w-224)//2+224,:];a=np.concatenate([a,np.repeat(a[-1:],8-len(a),axis=0)]);result.append(torch.from_numpy(a.copy()).permute(0,3,1,2).contiguous())
        return result


def probe(media,windows,meta,ffmpeg):
    import torch
    t=time.perf_counter();reference=[tsm.decode_eight_frames(media,a,b,width=meta['width'],height=meta['height'],ffmpeg=ffmpeg) for a,b in windows];legacy=time.perf_counter()-t
    result={}
    for name,decoder in [('v440_shared',old.shared_decode),('phase_corrected',phase_decode)]:
        t=time.perf_counter();xs=decoder(media,windows,meta['width'],meta['height'],ffmpeg);elapsed=time.perf_counter()-t
        result[name]={'seconds':elapsed,'rgb_exact':[bool(torch.equal(a,b)) for a,b in zip(reference,xs)],'normalized_exact':[bool(torch.equal(tsm.normalize_rgb_frames(a,torch),tsm.normalize_rgb_frames(b,torch))) for a,b in zip(reference,xs)],'per_frame_max_difference':[(a.to(torch.int16)-b.to(torch.int16)).abs().reshape(8,-1).max(dim=1).values.tolist() for a,b in zip(reference,xs)]}
    return {'windows':windows,'legacy_seconds':legacy,'candidates':result,'automatic_promotion':False}
