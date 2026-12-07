"""Optional local OWLv2 object inference and external egocentric contact evidence.
No download, no contact inferred from object boxes. External contact evidence is
import-only until a reviewed upstream model/runner is installed.
"""
from pathlib import Path
import math,re
from . import interaction_detection_v370 as det, semantic_summary_v380 as sem
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
from .interaction_timeline_v360 import require

PROMPTS=('cup','mug','coffee maker','kettle','filter','knife','fork','spoon','plate','bowl','cutting board','bread','toaster','pan','pot','stove','oven','fridge','cupboard','drawer','container','bottle','bag','sink','sponge','soap','cloth','tap','juicer','jug','vegetable','hand')

def verify_assets(folder,manifest):
    folder=folder.resolve();m=read_json(manifest);require(m['architecture']=='owlv2' and m.get('model_id') and m.get('revision') and m.get('provenance_url'),'Model provenance required');expected=m['files'];require(expected and any(n.endswith('.safetensors') for n in expected),'Safetensors required');actual={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()};require(actual==set(expected),'Asset listing mismatch')
    for n,h in expected.items():
        p=folder/n;require(p.resolve().is_relative_to(folder) and not p.is_symlink() and re.fullmatch(r'[0-9a-f]{64}',h) and file_digest(p)==h,'Asset fingerprint mismatch')
    require(not any(n.endswith(('.py','.bin','.pt','.pth','.pkl')) for n in expected),'Unsafe or unexpected model files');return m

def boxes(result,labels,width,height,threshold=.20):
    require(width>0 and height>0 and 0<threshold<=1,'Invalid image geometry');out=[]
    require(len(result['boxes'])==len(result['scores'])==len(result['labels']),'Detector output length mismatch')
    for b,s,l in zip(result['boxes'],result['scores'],result['labels']):
        s=float(s);l=int(l);require(math.isfinite(s) and 0<=s<=1 and 0<=l<len(labels),'Invalid model output');x1,y1,x2,y2=map(float,b);require(all(map(math.isfinite,(x1,y1,x2,y2))),'Nonfinite box');b=[max(0.,min(1.,x1/width)),max(0.,min(1.,y1/height)),max(0.,min(1.,x2/width)),max(0.,min(1.,y2/height))]
        if s>=threshold and b[0]<b[2] and b[1]<b[3]:out.append({'label':labels[l],'score':s,'box':b})
    return sorted(out,key=lambda x:(-x['score'],x['label'],x['box']))[:12]

def infer_images(folder,manifest,images,out,device='cpu',threshold=.20):
    """Local-only inference on a reviewed frame pack. Output is not ground truth."""
    import torch,transformers
    from PIL import Image
    from transformers import Owlv2Processor,Owlv2ForObjectDetection
    require(not out.exists() and images and len(images)<=300,'Require 1–300 images and new output');require(device in ('cpu','cuda') and (device!='cuda' or torch.cuda.is_available()),'Device unavailable');m=verify_assets(folder,manifest);processor=Owlv2Processor.from_pretrained(str(folder),local_files_only=True);model=Owlv2ForObjectDetection.from_pretrained(str(folder),local_files_only=True,use_safetensors=True).to(device).eval();rows=[]
    for i,p in enumerate(images):
        h=file_digest(p)
        with Image.open(p) as image:
            im=image.convert('RGB');w,hh=im.size;inputs=processor(text=[list(PROMPTS)],images=im,return_tensors='pt');inputs={k:v.to(device) for k,v in inputs.items()}
            with torch.inference_mode():outputs=model(**inputs);r=processor.post_process_grounded_object_detection(outputs=outputs,threshold=threshold,target_sizes=torch.tensor([[hh,w]],device=device))[0]
            result=boxes({k:r[k].detach().cpu().tolist() for k in ('boxes','scores','labels')},PROMPTS,w,hh,threshold)
        require(file_digest(p)==h,'Image changed');rows.append({'image':p.name,'sha256':h,'objects':result});print(f'V440 OWLv2 {i+1}/{len(images)}',flush=True)
    require(verify_assets(folder,manifest)==m,'Model assets changed');report={'status':'EXPERIMENTAL_OPEN_VOCABULARY_NOT_ACCURACY_VALIDATED','model_manifest_sha256':canonical_sha(m),'torch':str(torch.__version__),'transformers':transformers.__version__,'prompts':PROMPTS,'threshold':threshold,'images':rows,'automatic_promotion':False};write_report(out,report);return report

def import_contact(spec,media_sha,frames):
    """Strict externally generated evidence contract; no model inference claim."""
    require(spec['schema']=='actionlens-contact-v1' and spec['source_sha256']==media_sha and spec.get('model_id') and spec.get('provenance_url') and re.fullmatch(r'[a-f0-9]{64}',spec['checkpoint_sha256']),'Contact provenance mismatch');times={f['time'] for f in frames};seen=set();out=[]
    for r in spec['observations']:
        t=r['time'];require(t in times and r['hand_side'] in ('left','right','unknown') and r['state'] in ('none','self','other_person','portable_object','stationary_object','unknown'),'Invalid contact row');k=(t,r['hand_side'],r.get('object_id'));require(k not in seen and det.unit(r['score']),'Duplicate or invalid score');seen.add(k);out.append(dict(r))
    return {'status':'EXTERNAL_CONTACT_EVIDENCE_IMPORTED_NOT_VALIDATED','observations':out,'provenance_sha256':canonical_sha(spec),'automatic_promotion':False}
