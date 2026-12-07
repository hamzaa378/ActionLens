"""FP32 TSM batching equivalence probe; never replaces production inference."""
from pathlib import Path
import time, math
from . import custom_video_v390 as old, intelligence_v400 as prev
from .training_cohort_v160 import file_digest,write_report
require=prev.require

def compare(net,tensors,device,batch_size=4):
    import torch
    require(1<=batch_size<=8 and tensors and all(tuple(x.shape)==(1,24,224,224) and x.dtype==torch.float32 for x in tensors),'Invalid batch tensors')
    def sync():
        if str(device).startswith('cuda'):torch.cuda.synchronize(device)
    def probs(logits,n):
        x=logits.reshape(n,-1);require(x.shape==(n,397) and torch.isfinite(x).all(),'Invalid model logits');return torch.stack([torch.cat((torch.softmax(row[:97],0),torch.softmax(row[97:],0))) for row in x])
    net.eval()
    with torch.inference_mode():
        # Warm both paths separately. Same FP32 source tensors and same model.
        probs(net(tensors[0].to(device)),1);warm=torch.cat(tensors[:batch_size]).to(device);probs(net(warm),len(warm));sync();t=time.perf_counter();a=torch.cat([probs(net(x.to(device)),1).cpu() for x in tensors]);sync();single=time.perf_counter()-t;t=time.perf_counter();b=torch.cat([probs(net(torch.cat(tensors[i:i+batch_size]).to(device)),len(tensors[i:i+batch_size])).cpu() for i in range(0,len(tensors),batch_size)]);sync();batched=time.perf_counter()-t
    def pairs(x):return [(int(r[:97].argmax()),int(r[97:].argmax())) for r in x]
    return {'samples':len(tensors),'batch_size':batch_size,'single_seconds':single,'batch_seconds':batched,'probabilities_bit_exact':bool(torch.equal(a,b)),'max_abs_probability_difference':float((a-b).abs().max()),'top1_pair_matches':sum(x==y for x,y in zip(pairs(a),pairs(b))),'automatic_promotion':False,'scope':'Selected input tensors only; no full-cohort equivalence or accuracy claim.'}

def probe(root,media,out,device='auto',batch_size=4,samples=12):
    import torch
    from .epic_tsm_v080 import safe_checkpoint,load_official_tsm,decode_eight_frames,normalize_rgb_frames
    require(2<=samples<=48 and not out.exists(),'Invalid sample count or output exists');ckpt,repo,device,_,_,identity=old.native_assets(root,device);ff,fp=prev.require_video_tools();m=prev.probe_video(media,fp);require(m['probe_status']=='PROBED_UNVERIFIED' and m['duration_seconds']>=10,'Invalid source video');d=m['duration_seconds'];sha=file_digest(media);net,_=load_official_tsm(repo,safe_checkpoint(ckpt),device=device);inputs=[];memo={};t=time.perf_counter()
    for i in range(samples):
        center=2+(d-4)*i/(samples-1);span=(4.,2.,1.)[i%3];key=(center-span/2,center+span/2)
        if key not in memo:memo[key]=normalize_rgb_frames(decode_eight_frames(media,*key,width=m['width'],height=m['height'],ffmpeg=ff),torch)
        inputs.append(memo[key]);print(f'V430 FP32 probe decoded {i+1}/{samples}',flush=True)
    decode=time.perf_counter()-t;r=compare(net,inputs,device,batch_size);require(file_digest(media)==sha and file_digest(ckpt)==identity['checkpoint_sha256'],'Protected inputs changed');r.update(status='V430_BATCH_PROBE_NO_PROMOTION',device=device,source_sha256=sha,model=identity,decode_seconds=decode);out.parent.mkdir(parents=True,exist_ok=True);write_report(out,r);return r
