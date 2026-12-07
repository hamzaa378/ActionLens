"""Pinned OWLv2 asset provisioning and source-bound frame pack. Downloads opt-in."""
from pathlib import Path
import urllib.request, tempfile, shutil, subprocess, math
from . import external_perception_v440 as owl, studio_v440 as studio
from .training_cohort_v160 import canonical_sha,file_digest,write_report,read_json
require=studio.require
MODEL='google/owlv2-base-patch16-ensemble'
REV='7c77fc1316a353da3109f81d80ae118dd58fd55b'
WEIGHT_SHA='e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7'
FILES=('added_tokens.json','config.json','merges.txt','model.safetensors','preprocessor_config.json','special_tokens_map.json','tokenizer_config.json','vocab.json','README.md')

def provision(dest,authorize=False):
    require(authorize,'Explicit --authorize-download required (about 620 MB)');require(not dest.exists(),'Model folder already exists');dest.parent.mkdir(parents=True,exist_ok=True);require(shutil.disk_usage(dest.parent).free>=2*1024**3,'2 GiB free space required')
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        w=Path(td)/'bundle';folder=w/'model';folder.mkdir(parents=True)
        for name in FILES:
            print('V450 downloading',name,flush=True);url=f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}'
            with urllib.request.urlopen(url,timeout=120) as response,(folder/name).open('wb') as f:shutil.copyfileobj(response,f,1024*1024)
        require(file_digest(folder/'model.safetensors')==WEIGHT_SHA,'Pinned model digest mismatch');m={'architecture':'owlv2','model_id':MODEL,'revision':REV,'provenance_url':f'https://huggingface.co/{MODEL}/tree/{REV}','files':{n:file_digest(folder/n) for n in FILES}};write_report(w/'manifest.json',m);owl.verify_assets(folder,w/'manifest.json');w.rename(dest)
    return {'status':'V450_PINNED_OWL_ASSETS_READY','manifest_sha256':canonical_sha(m),'automatic_promotion':False}

def frame_pack(root,media,job,dest,count=12):
    require(1<=count<=60 and not dest.exists(),'Invalid frame pack request');_,p,r,frames=studio.audit_plan(root,media,job);ff,_=studio.prev.require_video_tools();require(frames,'No sampled timeline');idx=sorted({round(i*(len(frames)-1)/max(1,count-1)) for i in range(count)});dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        w=Path(td)/'pack';w.mkdir();rows=[]
        for i in idx:
            t=frames[i]['time'];name=f'frame_{i:05d}.png';f=w/name;subprocess.run([ff,'-hide_banner','-nostdin','-loglevel','error','-ss',str(t),'-i',str(media),'-map','0:v:0','-frames:v','1','-threads','1',str(f)],check=True,timeout=120);require(f.is_file(),'Frame unavailable');rows.append({'time':t,'image':name,'sha256':file_digest(f)})
        require(file_digest(media)==p['source_sha256'],'Source changed');m={'source_sha256':p['source_sha256'],'plan_sha256':canonical_sha(p),'frames':rows,'sampling':'Evenly spaced existing detector timestamps; not manually annotated.'};write_report(w/'frames.json',m);studio.prev.manifest(w);w.rename(dest)
    return {'status':'V450_SOURCE_BOUND_FRAME_PACK','frames':len(rows),'plan_sha256':m['plan_sha256']}

def infer(pack,bundle,out,device):
    require(not out.exists(),'Output exists');studio.prev.verify(pack);m=read_json(pack/'frames.json');require(m['frames'] and all(Path(f['image']).name==f['image'] for f in m['frames']) and len({f['time'] for f in m['frames']})==len(m['frames']),'Invalid frame pack');asset=owl.verify_assets(bundle/'model',bundle/'manifest.json');require(asset['model_id']==MODEL and asset['revision']==REV and asset['files']['model.safetensors']==WEIGHT_SHA,'Pinned OWLv2 identity mismatch');images=[pack/f['image'] for f in m['frames']];require(all(file_digest(p)==x['sha256'] for p,x in zip(images,m['frames'])),'Frame hash mismatch');out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        raw=owl.infer_images(bundle/'model',bundle/'manifest.json',images,Path(td)/'raw.json',device);require(len(raw['images'])==len(images),'Detector result length mismatch');frames=[]
        for x,y in zip(m['frames'],raw['images']):
            require(x['sha256']==y['sha256'] and x['image']==y['image'],'Frame order changed');frames.append({'time':x['time'],'objects':y['objects']})
        studio.prev.verify(pack);result={**raw,'source_sha256':m['source_sha256'],'plan_sha256':m['plan_sha256'],'frame_manifest_sha256':canonical_sha(m),'model_identity':{'model_id':MODEL,'revision':REV,'weight_sha256':WEIGHT_SHA},'frames':frames};write_report(out,result);return result
