"""Bounded cache-only temporal neural research. No media inference or production promotion."""
from pathlib import Path
import os,time,copy,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import advanced_v490 as a, learned_v480 as v
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report,ANNOTATION_REL,participant
V,N=v.V,v.N
METHODS=('reference','equal_scale','factorized','tcn','local_attention','neural_ensemble','balanced_ensemble')
EPOCHS=12
WIDTH=32
SEED=5001
require=v.require

def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

def marginals(records):
    p=np.asarray([np.concatenate(z) for r in records for z in v.probabilities(r['probabilities'])],dtype=np.float32).reshape(len(records),3,V+N)
    require(len(p)>0 and np.isfinite(p).all(),'Invalid full marginal probabilities')
    return p

def full_cache(records,path,identity):
    receipt=path.with_suffix('.json')
    if path.is_file() and receipt.is_file():
        try:
            r=read_json(receipt)
            if r.get('identity')==identity and r.get('sha256')==file_digest(path):
                with np.load(path,allow_pickle=False) as z:p=z['p']
                if p.shape==(len(records),3,V+N) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all() and np.allclose(p[:,:,:V].sum(-1),1,atol=1e-5) and np.allclose(p[:,:,V:].sum(-1),1,atol=1e-5):return p,True
        except (OSError,ValueError,KeyError,TypeError):pass
    p=marginals(records);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,p=p);os.replace(tmp,path);write_report(receipt,{'identity':identity,'sha256':file_digest(path)});return p,False

class LocalAttention(nn.Module):
    """Two-head self-attention over +/-4 anchors, no quadratic full-video matrix."""
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(WIDTH);self.qkv=nn.Linear(WIDTH,WIDTH*3);self.out=nn.Linear(WIDTH,WIDTH);self.bias=nn.Parameter(torch.zeros(2,9));self.ff=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,64),nn.GELU(),nn.Linear(64,WIDTH))
    def forward(self,x):
        t=len(x);q,k,val=self.qkv(self.norm(x)).reshape(t,3,2,WIDTH//2).unbind(1)
        idx=torch.arange(t,device=x.device)[:,None]+torch.arange(-4,5,device=x.device)[None,:];ok=(idx>=0)&(idx<t);idx=idx.clamp(0,t-1)
        score=(q[:,None]*k[idx]).sum(-1).transpose(1,2)/(WIDTH//2)**.5+self.bias[None];w=score.masked_fill(~ok[:,None],-1e9).softmax(-1);z=(w.transpose(1,2)[...,None]*val[idx]).sum(1).reshape(t,WIDTH);x=x+self.out(z);return x+self.ff(x)

class Temporal(nn.Module):
    def __init__(self,kind):
        super().__init__();require(kind in ('tcn','local_attention'),'Unknown architecture');self.kind=kind;self.proj=nn.Sequential(nn.Linear(3*(V+N),WIDTH),nn.LayerNorm(WIDTH),nn.GELU())
        if kind=='tcn':self.blocks=nn.ModuleList(nn.Conv1d(WIDTH,WIDTH,3,padding=d,dilation=d) for d in (1,2,4))
        else:self.blocks=nn.ModuleList([LocalAttention(),LocalAttention()])
        self.gate=nn.Linear(WIDTH,6);self.verb=nn.Linear(WIDTH,V);self.noun=nn.Linear(WIDTH,N)
        for m in (self.gate,self.verb,self.noun):nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
    def forward(self,p):
        # Entire video only, no cross-video padding or annotation features.
        x=self.proj(torch.log(p.clamp_min(1e-8)).clamp(-16,0).flatten(1)/8)
        for block in self.blocks:
            if self.kind=='tcn':x=x+F.gelu(block(x.T[None])[0].T)
            else:x=block(x)
        gate=(self.gate(x).reshape(-1,2,3)+torch.tensor([.7,.2,.1],device=x.device).log()).softmax(-1)
        pv=(p[:,:,:V]*gate[:,0,:,None]).sum(1);pn=(p[:,:,V:]*gate[:,1,:,None]).sum(1)
        # Bounded residuals reduce uncontrolled memorization of rare classes.
        return pv.clamp_min(1e-8).log()+2*torch.tanh(self.verb(x)),pn.clamp_min(1e-8).log()+2*torch.tanh(self.noun(x)),gate

def class_weights(labels,ids):
    y=np.concatenate([labels[k][labels[k]>=0] for k in ids]);require(len(y)>0,'No training labels');out=[]
    for arr,n in ((y//N,V),(y%N,N)):
        c=np.bincount(arr,minlength=n);w=np.sqrt(np.median(c[c>0])/np.maximum(c,1));out.append(torch.tensor(np.clip(w,.5,2.),dtype=torch.float32))
    return out

def fit_neural(data,labels,ids,kind,epochs=EPOCHS):
    torch.manual_seed(SEED+(0 if kind=='tcn' else 1));model=Temporal(kind);opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01);weights=class_weights(labels,ids)
    tensors={k:(torch.from_numpy(data[k]['p']),torch.as_tensor(labels[k],dtype=torch.long)) for k in ids};best=None;bestloss=float('inf');trace=[];stale=0
    for epoch in range(epochs):
        model.train();opt.zero_grad();loss_total=0.
        for k in ids:
            p,y=tensors[k];valid=y>=0;require(bool(valid.any()),'Empty training participant');lv,ln,_=model(p);loss=0.
            for z,t,w in ((lv[valid],y[valid]//N,weights[0]),(ln[valid],y[valid]%N,weights[1])):
                ce=F.cross_entropy(z,t,reduction='none');loss=loss+(.7*ce+.3*w[t]*(1-torch.exp(-ce)).pow(2)*ce).mean()/2
            require(bool(torch.isfinite(loss)),'Nonfinite neural training loss');(loss/len(ids)).backward();loss_total+=float(loss.detach())/len(ids)
        # Choose checkpoint by training loss only; validation participants never guide fitting.
        trace.append(loss_total)
        if loss_total<bestloss-1e-5:bestloss=loss_total;best=copy.deepcopy(model.state_dict());stale=0
        else:stale+=1
        if stale>=3:break
        nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    require(best is not None,'No neural checkpoint');model.load_state_dict(best);model.eval();return model,trace

def fit(data,labels,ids,epochs=EPOCHS):
    require(len(ids)==len(set(ids))==len({participant(k) for k in ids}),'Duplicate training participant');x,b,m,y,w,t,ix=a.training_arrays(data,labels,ids);w=a.weights(w,t);base=v.train(data,labels,ids)
    model={'base':base,'verb':a.factor_fit(x,b,m,ix,t,w,'verb'),'noun':a.factor_fit(x,b,m,ix,t,w,'noun'),'training':list(ids),'models':{},'loss':{}}
    for kind in ('tcn','local_attention'):model['models'][kind],model['loss'][kind]=fit_neural(data,labels,ids,kind,epochs)
    return model

def joint_decode(pv,pn,prior):
    # Exact full 97 x 300 Cartesian vocabulary, blocked for bounded memory.
    require(len(pv)==len(pn)>0,'Invalid marginal lengths');ids=[];conf=[];prior=np.asarray(prior).reshape(V,N)
    for i in range(0,len(pv),64):
        z=(v.log(pv[i:i+64])[:,:,None]+v.log(pn[i:i+64])[:,None,:]+.22*prior).reshape(-1,V*N);j=z.argmax(1);q=v.softmax(z);ids.extend(j.tolist());conf.extend(q[np.arange(len(j)),j].tolist())
    return np.asarray(ids),np.asarray(conf)

def predict(d,model):
    ix=d['ids'];m=d['mask'];b=v.log(d['base']);r=np.arange(len(ix));prior=model['base']['prior'];x=d['expanded'];factor=b+.5*np.einsum('ijk,k->ij',x,model['verb'])+.5*np.einsum('ijk,k->ij',x,model['noun'])+.22*prior[ix];out={}
    for name,z in (('reference',b),('equal_scale',v.log(d['equal'])),('factorized',factor)):
        z=np.where(m,z,-1e9);j=z.argmax(1);out[name]=(ix[r,j],d['base'][r,j] if name=='reference' else v.softmax(z)[r,j])
    ps=[]
    with torch.inference_mode():
        p=torch.from_numpy(d['p'])
        for kind,net in model['models'].items():
            lv,ln,gate=net(p);pv=lv.softmax(-1).numpy();pn=ln.softmax(-1).numpy();ps.append((pv,pn));out[kind]=joint_decode(pv,pn,prior)
    pv=(ps[0][0]+ps[1][0])/2;pn=(ps[0][1]+ps[1][1])/2;out['neural_ensemble']=joint_decode(pv,pn,prior)
    # A fixed mixture of full neural joint and the v490 factorized candidate distribution.
    # Exact decode over all classes; noncandidate scores retain the neural contribution.
    cf=v.softmax(np.where(m,factor,-1e9));pout=[];sout=[]
    for i in range(0,len(ix),64):
        end=min(i+64,len(ix));z=(v.log(pv[i:end])[:,:,None]+v.log(pn[i:end])[:,None,:]+.22*prior.reshape(V,N)).reshape(-1,V*N);q=.5*v.softmax(z)
        for j in range(end-i):q[j,ix[i+j,m[i+j]]]+=.5*cf[i+j,m[i+j]]
        j=q.argmax(1);pout.extend(j.tolist());sout.extend(q[np.arange(len(j)),j].tolist())
    out['balanced_ensemble']=(np.asarray(pout),np.asarray(sout));return out

def outer(data,labels,gt,held,memo,epochs=EPOCHS):
    train=sorted(k for k in data if participant(k)!=participant(held));require(len(train)>=3 and len({participant(k) for k in data})==len(data),'Require one video per >=4 participants')
    def get(ids):
        key=tuple(sorted(ids))
        if key not in memo:memo[key]=fit(data,labels,key,epochs)
        return memo[key]
    inner={k:[] for k in METHODS};oof={k:[] for k in METHODS};folds=[]
    for val in train:
        ids=[k for k in train if k!=val];pred=predict(data[val],get(ids));ok=labels[val]>=0;require(ok.any(),'Empty validation labels')
        for k,(p,s) in pred.items():inner[k].append(a.metric(data[val],labels[val],gt[val],p,s,val));oof[k].append((s[ok],p[ok]==labels[val][ok]))
        folds.append({'validation':val,'training':ids})
    means={k:np.mean(r,axis=0).tolist() for k,r in inner.items()};util={k:float(np.dot(z,[.5,.3,.2])) for k,z in means.items()};selected=max(METHODS,key=lambda k:(util[k],-METHODS.index(k)))
    cals={k:v.calibrator(np.concatenate([s for s,h in rows]),np.concatenate([h for s,h in rows])) for k,rows in oof.items()};model=get(train);out=predict(data[held],model);pred={k:{'labels':p.tolist(),'raw_confidence':s.tolist(),'confidence':v.calibrated(s,cals[k]).tolist()} for k,(p,s) in out.items()};pred['selected']=pred[selected]
    return {'held_out':held,'training':train,'inner_folds':folds,'inner_mean_accuracy_f1_map':means,'inner_utility':util,'selected_method':selected,'calibration':cals,'training_loss':model['loss'],'predictions':pred}

def score(data,labels,gt,frozen):
    # Reuse the previous scoring function unchanged with its method vocabulary set locally via equivalent generic aggregation.
    all_y=[];all_p={k:[] for k in METHODS+('selected',)};all_s={k:[] for k in all_p};maps={k:[] for k in all_p};per={};oracle={}
    from .action_eval import detection_metrics,validate_predictions
    for vid,f in frozen['folds'].items():
        d=data[vid];y=labels[vid];ok=y>=0;t=y[ok];all_y.extend(t.tolist());base=np.asarray(f['predictions']['reference']['labels'])[ok]==t;oracle[vid]=v.oracle(d,y);per[vid]={}
        for k,row in f['predictions'].items():
            p=np.asarray(row['labels'])[ok];s=np.asarray(row['confidence'])[ok];hit=p==t;all_p[k].extend(p.tolist());all_s[k].extend(s.tolist());mp=detection_metrics(gt[vid],validate_predictions(v.events(d,row['labels'],row['raw_confidence']),video_id=vid,duration=d['duration']))['mean_map'];maps[k].append(mp);per[vid][k]={'correct':int(hit.sum()),'accuracy':float(hit.mean()),'corrected':int((hit&~base).sum()),'introduced':int((base&~hit).sum()),'internal_map':mp}
    y=np.asarray(all_y);base=np.asarray(all_p['reference'])==y;agg={}
    for k,pr in all_p.items():
        p=np.asarray(pr);hit=p==y;agg[k]={'correct':int(hit.sum()),'corrected':int((hit&~base).sum()),'introduced':int((base&~hit).sum()),'action':v.class_metrics(y.tolist(),p.tolist()),'verb':v.class_metrics((y//N).tolist(),(p//N).tolist()),'noun':v.class_metrics((y%N).tolist(),(p%N).tolist()),'mean_video_internal_map':float(np.mean(maps[k])),'confidence':v.confidence_metrics(hit,all_s[k]),'selective_prediction':a.selectivity(y,p,all_s[k]),'error_decomposition':{'both_correct':int(hit.sum()),'verb_only_wrong':int(((p//N!=y//N)&(p%N==y%N)).sum()),'noun_only_wrong':int(((p//N==y//N)&(p%N!=y%N)).sum()),'both_wrong':int(((p//N!=y//N)&(p%N!=y%N)).sum())}}
    vectors={k:(r['action']['accuracy'],r['action']['macro_f1'],r['mean_video_internal_map']) for k,r in agg.items()};frontier=[k for k,z in vectors.items() if not any(all(x>=w for x,w in zip(b,z)) and any(x>w for x,w in zip(b,z)) for j,b in vectors.items() if j!=k)]
    return {'eligible':len(y),'aggregate':agg,'per_video':per,'oracle_per_video':oracle,'pareto_frontier_diagnostic':frontier}

def load(root):
    p=read_json(root/'reports/v450/experiment/plan.json');require(canonical_sha(p)==v.PLAN_SHA,'Frozen benchmark plan changed');sp=read_json(root/v.spatial.PLAN);require(canonical_sha(sp)==v.stageb.FROZEN_V340,'Frozen spatial plan changed');tp=read_json(root/v.third.PLAN);require(canonical_sha(tp)==sp['v320_plan_sha256'],'Third cache plan changed');ann=root/ANNOTATION_REL;require(file_digest(ann)==p['annotation_sha256']==sp['annotation_sha256'],'Annotation fingerprint mismatch');entries={x['entry']['video_id']:x for x in sp['videos']};require(set(entries)==set(v.VIDEOS),'Wrong cohort');data={};labels={};gt={};hits={}
    for vid in v.VIDEOS:
        row=entries[vid];e=row['entry'];require(e['role']=='additional_train' and tp['all_roles'][vid]=='additional_train' and e['media_sha256']==p['media_hashes'][vid],'Cache role/source mismatch');cp=v.cache.target(root,e,v.third.DIR);sha=file_digest(cp);require(sha==row['cache_sha256']==p['cache_hashes'][vid],'Cache fingerprint mismatch '+vid);records=v.cache.validate(read_json(cp),tp,e)
        identity={'cache_sha256':sha,'feature_sha256':file_digest(Path(v.__file__)),'implementation_sha256':file_digest(Path(a.__file__)),'numpy':np.__version__,'duration':e['duration']};data[vid],hit=a.cached_features(records,e['duration'],root/'reports/v490/features'/f'{vid}.npz',identity)
        data[vid]['p'],fullhit=full_cache(records,root/'reports/v500a/features'/f'{vid}.npz',{'cache_sha256':sha,'implementation_sha256':file_digest(Path(__file__)),'numpy':np.__version__});hits[vid]={'v490':hit,'full_marginals':fullhit};gt[vid]=v.read_actions(ann,vid);labels[vid]=v.attach_labels(data[vid],gt[vid]);ok=labels[vid]>=0;require(int(ok.sum())==v.BASE_ELIGIBLE[v.VIDEOS.index(vid)] and int((data[vid]['ids'][ok,0]==labels[vid][ok]).sum())==v.BASE_COUNTS[v.VIDEOS.index(vid)],'Historical baseline parity failed '+vid);print('V500A verified cache',vid,hits[vid],flush=True)
    require(file_digest(ann)==p['annotation_sha256'],'Annotation changed');return data,labels,gt,p,hits

def run(root,out):
    setup();require(not out.exists(),'Output exists; choose new job');start=time.perf_counter();data,labels,gt,p,hits=load(root);out.mkdir(parents=True);memo={};folds={};model_hashes={}
    for vid in sorted(data):
        f=outer(data,labels,gt,vid,memo);folds[vid]=f;model=memo[tuple(sorted(f['training']))];arrays={kind+'.'+k:t.detach().cpu().numpy() for kind,net in model['models'].items() for k,t in net.state_dict().items()};arrays.update({'factorized.verb':model['verb'],'factorized.noun':model['noun'],'compatibility.prior':model['base']['prior']});path=out/(vid+'_model.npz');np.savez_compressed(path,**arrays);model_hashes[path.name]=file_digest(path);print('V500A outer fold',vid,'selected',f['selected_method'],flush=True)
    frozen={'status':'V500A_NESTED_DEVELOPMENT_FROZEN','implementation_sha256':file_digest(Path(__file__)),'dependencies':{Path(x.__file__).name:file_digest(Path(x.__file__)) for x in (a,v)},'benchmark_plan_sha256':v.PLAN_SHA,'annotation_sha256':p['annotation_sha256'],'cache_hashes':p['cache_hashes'],'folds':folds,'model_hashes':model_hashes,'automatic_promotion':False,'independent_test':False,'unique_training_subsets':len(memo),'feature_cache_hits':hits,'torch':torch.__version__,'numpy':np.__version__,'training':{'device':'cpu','epochs_max':EPOCHS,'seed':SEED,'width':WIDTH,'selection_weights':[.5,.3,.2]}};write_report(out/'frozen.json',frozen);sha=file_digest(out/'frozen.json');result=score(data,labels,gt,read_json(out/'frozen.json'));require(file_digest(root/ANNOTATION_REL)==p['annotation_sha256'] and file_digest(out/'frozen.json')==sha,'Scoring inputs changed');result.update(status='V500A_NESTED_DEVELOPMENT_CV_NO_PROMOTION',frozen_sha256=sha,elapsed_seconds=time.perf_counter()-start,automatic_promotion=False,independent_test=False,limitations=['Five previously inspected participants; no independent test or backbone training.','Full vocabulary marginal decoding uses independent verb/noun scores plus training-only compatibility.','Offline bidirectional temporal context, not streaming.','Training-loss checkpoint selection, not early stopping on validation.','Internal temporal mAP and correctness AUROC/AP, not official challenge metrics.','No boundary refinement or contact inference in this stage.']);write_report(out/'score.json',result)
    return {'status':result['status'],'eligible':result['eligible'],'methods':{k:{'correct':r['correct'],'accuracy':r['action']['accuracy'],'macro_f1':r['action']['macro_f1'],'internal_map':r['mean_video_internal_map'],'confidence':r['confidence']} for k,r in result['aggregate'].items()},'selected_methods':{k:f['selected_method'] for k,f in folds.items()},'unique_training_subsets':len(memo),'feature_cache_hits':hits,'elapsed_seconds':result['elapsed_seconds'],'automatic_promotion':False,'independent_test':False}
