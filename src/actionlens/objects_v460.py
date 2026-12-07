"""Dense sampled OWLv2 inference with immutable frame checkpoints. No auto-promotion."""
import math, subprocess, tempfile, time, sys, re
from pathlib import Path
from . import models_v450 as pinned, external_perception_v440 as owl, studio_v440 as old, studio_v460 as studio
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
require=studio.require;prev=studio.prev

def validate_row(r,t):
    require(r['time']==t and isinstance(r['image_sha256'],str) and re.fullmatch('[a-f0-9]{64}',r['image_sha256']) and len(r['objects'])<=12,'Invalid frame record')
    for o in r['objects']:
        b=o['box'];require(o['label'] in owl.PROMPTS and math.isfinite(o['score']) and .2<=o['score']<=1 and len(b)==4 and all(math.isfinite(x) and 0<=x<=1 for x in b) and b[0]<b[2] and b[1]<b[3],'Invalid detection')

def run(root,media,job,bundle,dest_job,version='v440',device='cuda',stride=1,samples=0):
    import torch,transformers
    from PIL import Image
    from transformers import Owlv2Processor,Owlv2ForObjectDetection
    require(device in ('cpu','cuda') and (device!='cuda' or torch.cuda.is_available()),'Device unavailable');require(type(stride)==int and 1<=stride<=60 and type(samples)==int and 0<=samples<=1200,'Invalid sampling');adapter=studio if version=='v460' else old;_,p,r,frames=adapter.audit_plan(root,media,job);times=[f['time'] for f in frames][::stride];require(times and len(times)<=1200,'No or too many sampled timestamps');
    if samples and samples<len(times):times=[times[i] for i in sorted({round(j*(len(times)-1)/max(1,samples-1)) for j in range(samples)})]
    asset=owl.verify_assets(bundle/'model',bundle/'manifest.json');require(asset['model_id']==pinned.MODEL and asset['revision']==pinned.REV and asset['files']['model.safetensors']==pinned.WEIGHT_SHA,'Pinned asset mismatch');ff,_=prev.require_video_tools();import shutil
    ident={'source_sha256':p['source_sha256'],'plan_sha256':canonical_sha(p),'model_manifest_sha256':canonical_sha(asset),'model_identity':{'model_id':pinned.MODEL,'revision':pinned.REV,'weight_sha256':pinned.WEIGHT_SHA},'times':times,'stride':stride,'prompts':list(owl.PROMPTS),'threshold':.2,'device':device,'torch':str(torch.__version__),'transformers':transformers.__version__,'python':sys.version.split()[0],'pillow':__import__('PIL').__version__,'ffmpeg_sha256':file_digest(Path(shutil.which(ff) or ff).resolve()),'implementation':{x.name:file_digest(x) for x in map(Path,(__file__,owl.__file__,pinned.__file__))}};dest=prev.job_path(root,'v460_objects',dest_job);dest.mkdir(parents=True,exist_ok=True);path=dest/'checkpoint.json';model=None;processor=None
    with prev.old.lock(dest/'job.lock'):
        rows=[]
        if path.exists():
            cp=read_json(path);require(cp['identity']==ident and cp['rows_sha256']==canonical_sha(cp['rows']),'Object checkpoint mismatch');rows=cp['rows'];require(len(rows)<=len(times),'Invalid checkpoint length');[validate_row(x,t) for x,t in zip(rows,times)]
        for i,t in enumerate(times[len(rows):],len(rows)):
            if model is None:
                processor=Owlv2Processor.from_pretrained(str(bundle/'model'),local_files_only=True);model=Owlv2ForObjectDetection.from_pretrained(str(bundle/'model'),local_files_only=True,use_safetensors=True).to(device).eval()
            with tempfile.TemporaryDirectory(dir=dest) as td:
                img=Path(td)/'frame.png';subprocess.run([ff,'-hide_banner','-nostdin','-loglevel','error','-ss',str(t),'-i',str(media),'-map','0:v:0','-frames:v','1','-threads','1',str(img)],check=True,timeout=120);h=file_digest(img)
                with Image.open(img) as image:
                    im=image.convert('RGB');w,hh=im.size;inputs=processor(text=[list(owl.PROMPTS)],images=im,return_tensors='pt');inputs={k:v.to(device) for k,v in inputs.items()}
                    with torch.inference_mode():result=processor.post_process_grounded_object_detection(outputs=model(**inputs),threshold=.2,target_sizes=torch.tensor([[hh,w]],device=device))[0]
                    boxes=owl.boxes({k:result[k].detach().cpu().tolist() for k in ('boxes','scores','labels')},owl.PROMPTS,w,hh,.2)
                row={'time':t,'image_sha256':h,'objects':boxes};validate_row(row,t);rows.append(row)
            if (i+1)%5==0 or i+1==len(times):
                require(file_digest(media)==ident['source_sha256'],'Source changed');write_report(path,{'identity':ident,'rows':rows,'rows_sha256':canonical_sha(rows)});print(f'V460 OWLv2 {i+1}/{len(times)}',flush=True)
        require(file_digest(media)==ident['source_sha256'] and owl.verify_assets(bundle/'model',bundle/'manifest.json')==asset,'Source or model changed');out={'status':'V460_OWL_DENSE_PREDICTIONS_NOT_ACCURACY_VALIDATED',**ident,'frames':rows,'frames_sha256':canonical_sha(rows),'automatic_promotion':False};write_report(dest/'report.json',out)
    return {k:v for k,v in out.items() if k not in ('frames','times') }|{'frames':len(rows),'detections':sum(len(x['objects']) for x in rows),'report_sha256':file_digest(dest/'report.json')}
