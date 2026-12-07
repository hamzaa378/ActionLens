"""Direct fresh perception, without rendering v390 or v400 intermediate videos."""
from pathlib import Path
import math,shutil,subprocess,time
import numpy as np
from . import custom_video_v390 as custom, intelligence_v400 as prev, interaction_timeline_v360 as dense, epic_tsm_v080 as tsm, decode_v440 as decode, guarded_decode_v460 as guard
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
require=prev.require

def implementation():return {p.name:file_digest(p) for p in map(Path,(__file__,decode.__file__,tsm.__file__,custom.__file__,prev.__file__,guard.__file__))}

def inputs(root,media,device,enabled):
    ff,fp=prev.require_video_tools();meta=prev.probe_video(media,fp);require(media.is_file() and media.suffix.lower() in ('.mp4','.mov','.mkv') and meta['probe_status']=='PROBED_UNVERIFIED' and 10<=meta['duration_seconds']<=1200 and meta['width']>0 and meta['height']>0 and meta['video_stream_count']==1,'Require one video stream, 10–1200 seconds');ckpt,repo,device,verbs,nouns,model=custom.native_assets(root,device);detector=custom.detection_assets(root,enabled);ffpath=Path(shutil.which(ff) or ff).resolve();identity={'release':'0.46.0','media_sha256':file_digest(media),'duration':meta['duration_seconds'],'model':model,'detector':detector,'implementation':implementation(),'ffmpeg':subprocess.check_output([ff,'-version'],text=True,timeout=30).splitlines()[0],'ffmpeg_sha256':file_digest(ffpath),'numpy':np.__version__,'pillow':__import__('PIL').__version__,'size':[meta['width'],meta['height']]};return identity,meta,ckpt,repo,device,ff,verbs,nouns

def verify_data(w,identity):
    receipt=read_json(w/'complete.json');require(receipt['identity']==identity and set(receipt['files'])==({'recognition_cache.json','motion.json'}|({'detection_cache.json'} if identity['detector']['mode']!='disabled' else set())),'Perception receipt mismatch');require(all(file_digest(w/n)==h for n,h in receipt['files'].items()),'Perception file changed');r=read_json(w/'recognition_cache.json');require(r['identity']==identity and r['records_sha256']==canonical_sha(r['records']) and len(r['records'])==len(dense.cache.grid(identity['duration'],1.)),'Recognition cache mismatch');m=read_json(w/'motion.json');require(m['identity']==identity and m['motion_sha256']==canonical_sha([m['legacy'],m['compensated']]),'Motion cache mismatch');frames=custom.detection_frames(None,w,None,identity['duration'],None,identity);return r['records'],m,frames

def reconstruct(identity,records,m,frames,nouns,ratio):
    d=identity['duration'];ref_rows=dense.dense_rows(records,d,m['legacy']);reference=dense.select_summary(dense.events(ref_rows,'reference'),d,'diverse_motion')['segments'];rows=dense.dense_rows(records,d,m['compensated']);base=prev.analyze(rows,frames,m['compensated'],d,nouns,.15,reference);base.update(duration=d,detector_enabled=identity['detector']['mode']!='disabled');return base

def prepare(root,media,device='auto',enabled=True,certificate=None,certificate_sha=None):
    root=root.resolve();media=media.resolve();identity,meta,ckpt,repo,device,ff,verbs,nouns=inputs(root,media,device,enabled);identity['decode_certificate_sha256']=certificate_sha if certificate else None;g=guard.Guarded(media,meta,ff,certificate,certificate_sha) if certificate else None;key=canonical_sha(identity)[:40];w=prev.job_path(root,'v460_perception',key);w.mkdir(parents=True,exist_ok=True);t=time.perf_counter();stats={}
    with custom.lock(w/'job.lock'):
        if (w/'identity.json').exists():require(read_json(w/'identity.json')==identity,'Perception identity mismatch')
        else:write_report(w/'identity.json',identity)
        if (w/'complete.json').exists():records,m,frames=verify_data(w,identity);stats={'perception_reused':True,'crop_hits':0,'crop_misses':0,'gray_decodes':0}
        else:
            require(shutil.disk_usage(w).free>=2*1024**3,'2 GiB reserve required');net=None
            decoder=decode.CropCache(w/'crops',identity,g.get if g else lambda a,b:tsm.decode_eight_frames(media,a,b,width=meta['width'],height=meta['height'],ffmpeg=ff))
            def predict(a,b):
                nonlocal net
                import torch
                if net is None:net,_=tsm.load_official_tsm(repo,tsm.safe_checkpoint(ckpt),device=device)
                with torch.inference_mode():x=net(tsm.normalize_rgb_frames(decoder.get(a,b),torch).to(device)).reshape(-1)
                require(x.numel()==397 and torch.isfinite(x).all(),'Invalid TSM logits');return torch.cat((torch.softmax(x[:97],0),torch.softmax(x[97:],0))).cpu().tolist()
            # Exact cache only: sequential FP32, unchanged crop and sampling. Resume original grid.
            records=custom.records_for(w,identity,identity['duration'],predict);del net
            mpath=w/'motion.json';gray_decodes=0
            if mpath.exists():m=read_json(mpath);require(m['identity']==identity and m['motion_sha256']==canonical_sha([m['legacy'],m['compensated']]),'Motion resume mismatch')
            else:
                print('V460 motion: one grayscale decode for both profiles',flush=True);gray=prev.decode_gray_samples(media,ff,max_samples=1201);legacy=dense.motion_profile(gray);comp=prev.motion_profile(gray);m={'identity':identity,'legacy':legacy,'compensated':comp,'motion_sha256':canonical_sha([legacy,comp])};write_report(mpath,m);gray_decodes=1
            print('V460 detection: resume or extract sampled hands and objects',flush=True);frames=custom.detection_frames(root,w,media,identity['duration'],ff,identity);require(file_digest(media)==identity['media_sha256'] and file_digest(ckpt)==identity['model']['checkpoint_sha256'] and custom.detection_assets(root,enabled)==identity['detector'],'Protected inputs changed');names=['recognition_cache.json','motion.json']+(['detection_cache.json'] if enabled else []);write_report(w/'complete.json',{'identity':identity,'files':{n:file_digest(w/n) for n in names}});stats={'perception_reused':False,'crop_hits':decoder.hits,'crop_misses':decoder.misses,'gray_decodes':gray_decodes}
        require(file_digest(media)==identity['media_sha256'],'Source changed');stats.update(guarded_shared=g.shared_count if g else 0,guarded_fallback=g.fallback_count if g else 0,seconds=round(time.perf_counter()-t,6),intermediate_mp4_encodes=0);return key,identity,records,m,frames,nouns,verbs,stats

def load(root,media,key):
    w=prev.job_path(root,'v460_perception',key);identity=read_json(w/'identity.json');require(canonical_sha(identity)[:40]==key and identity['implementation']==implementation() and file_digest(media)==identity['media_sha256'],'Perception lineage mismatch');verbs,nouns=prev.vocabulary(root,identity);records,m,frames=verify_data(w,identity);return identity,records,m,frames,nouns,verbs
