"""Opt-in local supervised training. No network downloads or automatic promotion.
Detector: torchvision Faster R-CNN MobileNetV3 FPN. Interaction: geometry MLP.
"""
import math, random, json, re
from pathlib import Path
from .training_cohort_v160 import file_digest, canonical_sha, read_json, write_report
from .interaction_timeline_v360 import require
from .recognition_v420 import interaction_features

def dataset(spec,root,kind):
    require(spec.get('schema')=='actionlens-'+kind+'-v1','Wrong annotation schema');classes=spec.get('classes',[])
    if kind=='objects':require(isinstance(classes,list) and classes and len(classes)<=300 and len(set(classes))==len(classes) and all(isinstance(x,str) and 0<len(x)<=100 for x in classes),'Invalid class vocabulary')
    records=spec['records'];require(isinstance(records,list) and records,'Empty dataset');seen=set();roles={};parts={'train':[],'validation':[]}
    for r in records:
        pid=r['participant'];role=r['split'];require(isinstance(pid,str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}',pid) and role in parts,'Bad participant or split');require(roles.setdefault(pid,role)==role,'Participant leakage')
        if kind=='objects':
            p=(root/r['image']).resolve();require(p.is_relative_to(root.resolve()) and p.is_file(),'Image missing/outside root');h=file_digest(p);require(h==r['sha256'] and h not in seen,'Image hash mismatch or duplicate');seen.add(h)
            boxes=r['objects'];require(r.get('reviewed') is True and isinstance(boxes,list),'Explicitly reviewed object annotations required');
            for o in boxes:
                b=o['box'];require(o['label'] in classes and len(b)==4 and all(type(x) in (float,int) and math.isfinite(x) and 0<=x<=1 for x in b) and b[0]<b[2] and b[1]<b[3],'Invalid annotated box')
            r={**r,'path':p}
        else:
            require(type(r['contact']) is bool,'Human contact label required');f=interaction_features(r['hand'],r['box'],r['score'],r.get('streak',1));key=canonical_sha({'hand':r['hand'],'box':r['box'],'score':r['score'],'streak':r.get('streak',1)});require(key not in seen,'Duplicate geometry sample');seen.add(key);r={**r,'features':f}
        parts[role].append(r)
    require(all(parts.values()),'Both participant-disjoint splits required')
    if kind=='objects':require(all(any(r['objects'] for r in rr) for rr in parts.values()),'At least one positive box in each split required')
    if kind=='interaction':require(all({r['contact'] for r in a}=={True,False} for a in parts.values()),'Both contact classes required in each split')
    return classes,parts

def model(kind,classes):
    import torch
    if kind=='interaction':return torch.nn.Sequential(torch.nn.Linear(12,32),torch.nn.ReLU(),torch.nn.Linear(32,16),torch.nn.ReLU(),torch.nn.Linear(16,1))
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
    return fasterrcnn_mobilenet_v3_large_320_fpn(weights=None,weights_backbone=None,num_classes=len(classes)+1,min_size=320,max_size=480,box_detections_per_img=30)

def sample(r,classes,device):
    import torch
    from PIL import Image
    import numpy as np
    require(file_digest(r['path'])==r['sha256'],'Image changed during training')
    with Image.open(r['path']) as im:a=np.asarray(im.convert('RGB')).copy()
    h,w=a.shape[:2];x=torch.from_numpy(a).permute(2,0,1).float().div(255).to(device);b=torch.tensor([o['box'] for o in r['objects']],dtype=torch.float32,device=device).reshape(-1,4)*torch.tensor([w,h,w,h],device=device);y=torch.tensor([classes.index(o['label'])+1 for o in r['objects']],dtype=torch.int64,device=device)
    return x,{'boxes':b,'labels':y}

def counts(pred,target,threshold=.5):
    from .interaction_detection_v370 import iou
    used=set();tp=fp=0
    for o in sorted(pred,key=lambda x:-x['score']):
        if o['score']<threshold:continue
        matches=[(iou(o['box'],g['box']),i) for i,g in enumerate(target) if i not in used and o['label']==g['label']]
        if matches and max(matches)[0]>=.5:used.add(max(matches)[1]);tp+=1
        else:fp+=1
    return tp,fp,len(target)-len(used)

def predict_image(net,x,classes,threshold=.35):
    import torch
    h,w=x.shape[-2:];net.eval()
    with torch.inference_mode():p=net([x])[0]
    out=[]
    for b,k,s in zip(p['boxes'].cpu().tolist(),p['labels'].cpu().tolist(),p['scores'].cpu().tolist()):
        b=[max(0.,min(1.,v/z)) for v,z in zip(b,[w,h,w,h])]
        if s>=threshold and 1<=k<=len(classes) and b[0]<b[2] and b[1]<b[3]:out.append({'box':b,'label':classes[k-1],'score':s})
    return out[:12]

def train(spec_path,out,kind,device='cpu',epochs=3,authorize=False):
    import torch
    require(authorize and kind in ('objects','interaction') and 1<=epochs<=50 and not out.exists(),'Explicit training authorization, new output directory and 1–50 epochs required');require(device in ('cpu','cuda') and (device!='cuda' or torch.cuda.is_available()),'Device unavailable');spec=read_json(spec_path);spec_hash=file_digest(spec_path);classes,parts=dataset(spec,spec_path.parent,kind);torch.manual_seed(42);rng=random.Random(42);net=model(kind,classes).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0003);history=[]
    # Do not select a checkpoint on the validation set; fixed epoch count.
    for ep in range(epochs):
        net.train();order=list(parts['train']);rng.shuffle(order);losses=[]
        for r in order:
            opt.zero_grad()
            if kind=='objects':
                x,y=sample(r,classes,device);loss=sum(net([x],[y]).values())
            else:
                x=torch.tensor([r['features']],dtype=torch.float32,device=device);y=torch.tensor([[float(r['contact'])]],device=device);loss=torch.nn.functional.binary_cross_entropy_with_logits(net(x),y)
            require(torch.isfinite(loss).item(),'Nonfinite loss');loss.backward();opt.step();losses.append(float(loss.detach()))
        history.append(sum(losses)/len(losses));print('V420 training epoch',ep+1,history[-1],flush=True)
    net.eval();tp=fp=fn=tn=0
    with torch.inference_mode():
        for r in parts['validation']:
            if kind=='objects':
                x,_=sample(r,classes,device);a,b,c=counts(predict_image(net,x,classes,.5),r['objects']);tp+=a;fp+=b;fn+=c
            else:
                z=net(torch.tensor([r['features']],dtype=torch.float32,device=device)).sigmoid().item()>=.5;y=r['contact'];tp+=z and y;fp+=z and not y;fn+=not z and y;tn+=not z and not y
    require(file_digest(spec_path)==spec_hash,'Annotation file changed');out.mkdir(parents=True,exist_ok=False);torch.save(net.state_dict(),out/'weights.pt');report={'schema':'actionlens-domain-model-v1','kind':kind,'classes':classes,'checkpoint_sha256':file_digest(out/'weights.pt'),'annotation_sha256':spec_hash,'epochs':epochs,'seed':42,'train_count':len(parts['train']),'validation_count':len(parts['validation']),'train_participants':sorted({r['participant'] for r in parts['train']}),'validation_participants':sorted({r['participant'] for r in parts['validation']}),'loss':history,'tp':tp,'fp':fp,'fn':fn,'tn':tn if kind=='interaction' else None,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'automatic_promotion':False,'pretrained':False,'implementation':file_digest(Path(__file__)),'limitations':'Local validation only; object metrics at score .5 and IoU .5, not COCO mAP; contact classifier requires reviewed contact labels.'};write_report(out/'model.json',report);return report

def load(folder,kind,device='cpu'):
    import torch
    r=read_json(folder/'model.json');require(r['schema']=='actionlens-domain-model-v1' and r['kind']==kind and r['implementation']==file_digest(Path(__file__)) and file_digest(folder/'weights.pt')==r['checkpoint_sha256'],'Model manifest mismatch');net=model(kind,r['classes']);net.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True),strict=True);return net.to(device).eval(),r
