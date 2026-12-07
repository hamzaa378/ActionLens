"""Small opt-in raw OWLv2 acquisition. Reprocess retained candidates without GPU.
Original v460 records remain untouched. No accuracy claim.
"""
from pathlib import Path
import math,sys,subprocess,tempfile,shutil
from . import research_v470 as research, objects_v460 as old
from .training_cohort_v160 import file_digest,canonical_sha,read_json,write_report
require=research.require

def normalize(result,labels,w,h,threshold=.10):
    require(w>0 and h>0 and 0<threshold<=1,'Invalid geometry/threshold');require(len(result['boxes'])==len(result['scores'])==len(result['labels']),'Invalid lengths');out=[]
    for b,s,l in zip(result['boxes'],result['scores'],result['labels']):
        s=float(s);l=int(l);require(len(b)==4 and all(math.isfinite(x) for x in b) and 0<=s<=1 and 0<=l<len(labels),'Invalid prediction');b=[max(0.,min(1.,float(x)/(w if i%2==0 else h))) for i,x in enumerate(b)]
        if s>=threshold and b[0]<b[2] and b[1]<b[3]:out.append({'label':labels[l],'score':s,'box':b})
    return sorted(out,key=lambda o:(-o['score'],o['label'],o['box']))

def variants(boxes):
    out={}
    for t in (.2,.3,.4):
        filtered=[x for x in boxes if x['score']>=t]
        for i in (.3,.5,.7):
            kept=len(research.nms(filtered,i))
            for cap in (12,24,48):out[f't{t}_iou{i}_cap{cap}']=min(cap,kept)
    return out

def run(root,media,prior,expected,bundle,out,device='cuda',samples=12):
    import torch,transformers
    from PIL import Image
    from transformers import Owlv2Processor,Owlv2ForObjectDetection
    require(type(samples)==int and 1<=samples<=60,'Pilot only: 1–60 frames');require(device in ('cpu','cuda') and (device!='cuda' or torch.cuda.is_available()),'Device unavailable');require(file_digest(prior)==expected,'Prior report SHA mismatch');r=read_json(prior);h=file_digest(media);require(r['source_sha256']==h and r['frames_sha256']==canonical_sha(r['frames']) and r['model_identity']=={'model_id':old.pinned.MODEL,'revision':old.pinned.REV,'weight_sha256':old.pinned.WEIGHT_SHA},'Prior lineage mismatch');[old.validate_row(f,f['time']) for f in r['frames']];asset=old.owl.verify_assets(bundle/'model',bundle/'manifest.json');require(canonical_sha(asset)==r['model_manifest_sha256'],'Model manifest mismatch');ff,_=old.prev.require_video_tools();times=r['times'];require(times and times==[f['time'] for f in r['frames']],'Prior grid mismatch');times=[times[i] for i in sorted({round(j*(len(times)-1)/max(1,samples-1)) for j in range(samples)})];ident={'source_sha256':h,'prior_sha256':expected,'model_manifest_sha256':canonical_sha(asset),'times':times,'prompts':list(old.owl.PROMPTS),'threshold':.10,'device':device,'torch':str(torch.__version__),'transformers':transformers.__version__,'python':sys.version.split()[0],'pillow':__import__('PIL').__version__,'scipy':__import__('scipy').__version__,'numpy':__import__('numpy').__version__,'ffmpeg_sha256':file_digest(Path(shutil.which(ff) or ff).resolve()),'implementation':file_digest(Path(__file__))};out.mkdir(parents=True,exist_ok=True);cp=out/'checkpoint.json';rows=[];stat=media.stat();signature=(stat.st_size,stat.st_mtime_ns);model=None
    with old.prev.old.lock(out/'job.lock'):
        if cp.exists():
            c=read_json(cp);require(c['identity']==ident and c['rows_sha256']==canonical_sha(c['rows']) and len(c['rows'])<=len(times) and [x['time'] for x in c['rows']]==times[:len(c['rows'])],'Raw checkpoint mismatch');rows=c['rows']
        for j,t in enumerate(times[len(rows):],len(rows)):
            if model is None:
                processor=Owlv2Processor.from_pretrained(str(bundle/'model'),local_files_only=True,use_fast=False);model=Owlv2ForObjectDetection.from_pretrained(str(bundle/'model'),local_files_only=True,use_safetensors=True).to(device).eval()
            with tempfile.TemporaryDirectory(dir=out) as td:
                p=Path(td)/'frame.png';subprocess.run([ff,'-hide_banner','-nostdin','-loglevel','error','-ss',str(t),'-i',str(media),'-map','0:v:0','-frames:v','1','-threads','1',str(p)],check=True,timeout=120);imhash=file_digest(p);require(imhash==next(f['image_sha256'] for f in r['frames'] if f['time']==t),'Frame fingerprint differs from prior');
                with Image.open(p) as image:
                    im=image.convert('RGB');w,hh=im.size;x=processor(text=[list(old.owl.PROMPTS)],images=im,return_tensors='pt');x={k:v.to(device) for k,v in x.items()}
                    with torch.inference_mode():z=processor.post_process_grounded_object_detection(outputs=model(**x),threshold=.10,target_sizes=torch.tensor([[hh,w]],device=device))[0]
                    boxes=normalize({k:z[k].detach().cpu().tolist() for k in ('boxes','scores','labels')},old.owl.PROMPTS,w,hh)
                rows.append({'time':t,'image_sha256':imhash,'objects':boxes})
            if (j+1)%5==0 or j+1==len(times):
                s=media.stat();require((s.st_size,s.st_mtime_ns)==signature,'Source metadata changed');write_report(cp,{'identity':ident,'rows':rows,'rows_sha256':canonical_sha(rows)});print(f'V470 RAW OWL {j+1}/{len(times)}',flush=True)
        require(file_digest(media)==h and file_digest(prior)==expected and old.owl.verify_assets(bundle/'model',bundle/'manifest.json')==asset,'Source/model changed');aggregate={};baseline_matches=0
        for f in rows:
            for k,v in variants(f['objects']).items():aggregate[k]=aggregate.get(k,0)+v
            baseline_matches+=int([x for x in f['objects'] if x['score']>=.2][:12]==next(x['objects'] for x in r['frames'] if x['time']==f['time']))
        result={'status':'V470_RAW_PILOT_NOT_ACCURACY_VALIDATED','identity':ident,'frames':rows,'frames_sha256':canonical_sha(rows),'counts':aggregate,'baseline_exact_frames':baseline_matches,'automatic_promotion':False,'limitations':'Retained grounded predictions above .10, not all network logits. NMS counts are not accuracy. Source content hashed at start/end, metadata at checkpoints.'};write_report(out/'report.json',result);return {k:v for k,v in result.items() if k!='frames'}|{'frames':len(rows),'raw_boxes':sum(len(f['objects']) for f in rows),'report_sha256':file_digest(out/'report.json')}
