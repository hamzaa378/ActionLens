"""Cache-only nonlinear ranking and sequence development CV. No production promotion."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import math,time,os
import numpy as np
from . import learned_v480 as v
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report,ANNOTATION_REL,participant
from .action_eval import detection_metrics,validate_predictions

METHODS=('reference','equal_scale','learned_compatibility','nonlinear','balanced_nonlinear','neural','boosted','factorized','sequence')
V,N=v.V,v.N
require=v.require
log=v.log

# Deterministic bounded feature expansion. Shared across all classes.
def expand(x):
    x=np.asarray(x,dtype=np.float32)
    return np.concatenate((x,np.tanh(x),np.minimum(x*x,9),x[...,1:4]*x[...,5:6],x[...,1:4]*x[...,6:7]),axis=-1)

def prepare(d):
    d=dict(d);d['expanded']=expand(d['x']);return d

def training_arrays(data,labels,ids):
    X=[];B=[];M=[];Y=[];W=[];T=[];I=[]
    for vid in ids:
        d=data[vid];y=labels[vid];hit=(d['ids']==y[:,None])&d['mask']&(y[:,None]>=0);keep=hit.any(1)
        X.append(d['expanded'][keep]);B.append(log(d['base'][keep]));M.append(d['mask'][keep]);Y.append(hit[keep]);T.append(y[keep]);I.append(d['ids'][keep]);W.append(np.full(int(keep.sum()),1/max(1,int(keep.sum()))))
    require(sum(map(len,T))>0,'No candidate-supported training data')
    return tuple(np.concatenate(z) for z in (X,B,M,Y,W,T,I))

def weights(w,t,balanced=False):
    w=w.copy()
    if balanced:
        c=np.bincount(t,minlength=V*N);w*=np.minimum(3.,np.sqrt(np.median(c[c>0])/c[t]))
    return w/w.sum()

def linear_fit(x,b,m,y,w,steps=40):
    coef=np.zeros(x.shape[-1]);flat=x.reshape(-1,x.shape[-1]).astype(np.float64);
    for _ in range(steps):
        p=v.softmax(np.where(m,b+(flat@coef).reshape(b.shape),-1e9));g=flat.T@((p-y)*w[:,None]).ravel()+.08*coef;coef=np.clip(coef-.18*g,-2,2)
    return coef

def factor_fit(x,b,m,ids,t,w,divisor,steps=32):
    # Marginal conditional likelihood over candidate groups, not independent class-ID memorization.
    group=ids//N if divisor=='verb' else ids%N;truth=t//N if divisor=='verb' else t%N;hit=(group==truth[:,None])&m
    coef=np.zeros(x.shape[-1]);flat=x.reshape(-1,x.shape[-1]).astype(np.float64)
    for _ in range(steps):
        p=v.softmax(np.where(m,b+(flat@coef).reshape(b.shape),-1e9));q=p*hit;q/=np.maximum(q.sum(1,keepdims=True),1e-30);g=flat.T@((p-q)*w[:,None]).ravel()+.08*coef;coef=np.clip(coef-.18*g,-2,2)
    return coef

def neural_fit(x,b,m,y,w):
    # Small trainable tanh MLP; deterministic initialization, bounded full-batch steps.
    flat=x.reshape(-1,9).astype(np.float64);rng=np.random.default_rng(490);W=rng.normal(0,.15,(9,8));h0=np.zeros(8);u=np.zeros(8)
    for _ in range(24):
        h=np.tanh(flat@W+h0);p=v.softmax(np.where(m,b+(h@u).reshape(b.shape),-1e9));g=((p-y)*w[:,None]).ravel();du=h.T@g+.04*u;dh=(g[:,None]*u)*(1-h*h);dW=flat.T@dh+.04*W;db=dh.sum(0);W=np.clip(W-.25*dW,-2,2);u=np.clip(u-.25*du,-2,2);h0=np.clip(h0-.25*db,-2,2)
    return W,h0,u

def stump_design(x):
    # Fixed bins, not fitted on validation/test labels. 27 binary features.
    return np.stack([x[...,j]>t for j in range(9) for t in (-.5,0.,.5)],axis=-1).astype(np.float32)

def boost_fit(x,b,m,y,w):
    a=stump_design(x).reshape(-1,27).astype(np.float64);coef=np.zeros(27);z=b.copy();out=[]
    for _ in range(24):
        p=v.softmax(np.where(m,z,-1e9));res=((y-p)*w[:,None]).ravel();h=(p*(1-p)*w[:,None]).ravel();g=a.T@res;den=a.T@h+.05;gain=g*g/den;j=int(np.argmax(gain));delta=float(np.clip(.35*g[j]/den[j],-.5,.5));coef[j]+=delta;z+=delta*a[:,j].reshape(b.shape);out.append((j,delta))
    return coef,out

def transitions(labels,ids):
    counts=[np.ones((k,k),dtype=float)*.25 for k in (V,N)]
    for vid in ids:
        y=labels[vid];ok=(y[:-1]>=0)&(y[1:]>=0);a=y[:-1][ok];b=y[1:][ok]
        for c,u,z in zip(counts,(a//N,a%N),(b//N,b%N)):np.add.at(c,(u,z),1)
    return [np.clip(log(c/c.sum(1,keepdims=True))-log(c.sum(0)/c.sum()),-2,2) for c in counts]

def fit(data,labels,ids):
    require(len(set(ids))==len(ids) and len({participant(i) for i in ids})==len(ids),'Duplicate training participant')
    x,b,m,y,w,t,ix=training_arrays(data,labels,ids);w0=weights(w,t);wb=weights(w,t,True);base=v.train(data,labels,ids)
    co=linear_fit(x,b,m,y,w0);bal=linear_fit(x,b,m,y,wb);boost,stumps=boost_fit(x[...,:9],b,m,y,w0)
    return {'base':base,'nonlinear':co,'balanced':bal,'boost':boost,'stumps':stumps,'neural':neural_fit(x[...,:9],b,m,y,w0),'verb':factor_fit(x,b,m,ix,t,w0,'verb'),'noun':factor_fit(x,b,m,ix,t,w0,'noun'),'transitions':transitions(labels,ids),'training':list(ids)}

def seq_decode(z,ids,mask,trans):
    # Top 12 local candidates; transition scores learned exclusively on training participants.
    idx=np.argsort(-np.where(mask,z,-1e9),axis=1,kind='stable')[:,:12];r=np.arange(len(z))[:,None];ks=ids[r,idx];em=np.where(mask[r,idx],z[r,idx],-1e9);dp=em[0].copy();back=[]
    for i in range(1,len(z)):
        a,b=ks[i-1],ks[i];tr=.15*trans[0][a[:,None]//N,b[None,:]//N]+.15*trans[1][a[:,None]%N,b[None,:]%N];s=dp[:,None]+tr;best=s.argmax(0);back.append(best);dp=em[i]+s[best,np.arange(len(best))]
    j=int(dp.argmax());path=[j]
    for bp in reversed(back):j=int(bp[j]);path.append(j)
    return idx[np.arange(len(z)),np.asarray(path[::-1])]

def predict(d,model):
    b=log(d['base']);x=d['expanded'];ix=d['ids'];m=d['mask'];prior=.22*model['base']['prior'][ix];res=np.einsum('ijk,k->ij',d['x'],model['base']['coef']);
    def lin(k):return np.einsum('ijk,k->ij',x,model[k])
    nl=b+lin('nonlinear');factor=b+.5*lin('verb')+.5*lin('noun')+prior
    W,h0,u=model['neural'];neural=b+np.einsum('ijk,k->ij',np.tanh(d['x']@W+h0),u)
    scores=(b,log(d['equal']),b+res+prior,nl,b+lin('balanced'),neural,b+np.einsum('ijk,k->ij',stump_design(d['x']),model['boost']),factor,factor)
    out={}
    for name,z in zip(METHODS,scores):
        z=np.where(m,z,-1e9);j=seq_decode(z,ix,m,model['transitions']) if name=='sequence' else z.argmax(1);r=np.arange(len(z));s=d['base'][r,j] if name=='reference' else v.softmax(z)[r,j];out[name]=(ix[r,j],s)
    return out

def metric(d,y,gt,p,s,vid):
    ok=y>=0;t=y[ok];q=p[ok];a=float((q==t).mean());f=v.class_metrics(t.tolist(),q.tolist())['macro_f1'];m=detection_metrics(gt,validate_predictions(v.events(d,p.tolist(),s.tolist()),video_id=vid,duration=d['duration']))['mean_map'];return np.array([a,f,m])

def outer(data,labels,gt,held,memo):
    train_ids=sorted(k for k in data if participant(k)!=participant(held));require(len(train_ids)>=3,'Need >=4 participants');require(len({participant(k) for k in data})==len(data),'Require one video per participant')
    def get(ids):
        key=tuple(sorted(ids))
        if key not in memo:memo[key]=fit(data,labels,key)
        return memo[key]
    inner={k:[] for k in METHODS};oof={k:[] for k in METHODS};folds=[]
    for val in train_ids:
        ids=[k for k in train_ids if k!=val];pred=predict(data[val],get(ids));ok=labels[val]>=0;require(ok.any(),'Empty validation labels')
        for k,(p,s) in pred.items():inner[k].append(metric(data[val],labels[val],gt[val],p,s,val));oof[k].append((s[ok],p[ok]==labels[val][ok]))
        folds.append({'validation':val,'training':ids})
    means={k:np.mean(a,axis=0).tolist() for k,a in inner.items()};utilities={k:float(np.dot(a,[.5,.3,.2])) for k,a in means.items()};selected=max(METHODS,key=lambda k:(utilities[k],-METHODS.index(k)))
    cals={k:v.calibrator(np.concatenate([a for a,b in rows]),np.concatenate([b for a,b in rows])) for k,rows in oof.items()};model=get(train_ids);out=predict(data[held],model)
    result={k:{'labels':p.tolist(),'raw_confidence':s.tolist(),'confidence':v.calibrated(s,cals[k]).tolist()} for k,(p,s) in out.items()};result['selected']=result[selected]
    return {'held_out':held,'training':train_ids,'inner_folds':folds,'inner_mean_accuracy_f1_map':means,'inner_utility':utilities,'selected_method':selected,'calibration':cals,'coefficients':{k:model[k].tolist() for k in ('nonlinear','balanced','boost','verb','noun')},'neural_parameters':[a.tolist() for a in model['neural']],'predictions':result}

def selectivity(y,p,s):
    hit=np.asarray(y)==np.asarray(p);s=np.asarray(s);order=np.argsort(-s,kind='stable');return [{'target_coverage':c,'retained':max(1,math.ceil(len(hit)*c)),'accuracy':float(hit[order[:max(1,math.ceil(len(hit)*c))]].mean())} for c in (.25,.5,.75,1.)]

def score(data,labels,gt,frozen):
    report={};all_y=[];all_p={k:[] for k in METHODS+('selected',)};all_s={k:[] for k in all_p};maps={k:[] for k in all_p};oracle_rows={}
    for vid,f in frozen['folds'].items():
        d=data[vid];y=labels[vid];valid=y>=0;t=y[valid];all_y.extend(t.tolist());oracle_rows[vid]=v.oracle(d,y);r={};base=np.asarray(f['predictions']['reference']['labels'])[valid]==t
        for name,p in f['predictions'].items():
            pred=np.asarray(p['labels'])[valid];s=np.asarray(p['confidence'])[valid];hit=pred==t;all_p[name].extend(pred.tolist());all_s[name].extend(s.tolist());m=detection_metrics(gt[vid],validate_predictions(v.events(d,p['labels'],p['raw_confidence']),video_id=vid,duration=d['duration']))['mean_map'];maps[name].append(m)
            r[name]={'correct':int(hit.sum()),'accuracy':float(hit.mean()),'corrected':int((hit&~base).sum()),'introduced':int((base&~hit).sum()),'internal_map':m}
        report[vid]=r
    y=np.asarray(all_y);agg={}
    for name,pr in all_p.items():
        p=np.asarray(pr);correct=p==y;b=np.asarray(all_p['reference'])==y;agg[name]={'correct':int(correct.sum()),'corrected':int((correct&~b).sum()),'introduced':int((b&~correct).sum()),'action':v.class_metrics(y.tolist(),p.tolist()),'verb':v.class_metrics((y//N).tolist(),(p//N).tolist()),'noun':v.class_metrics((y%N).tolist(),(p%N).tolist()),'mean_video_internal_map':float(np.mean(maps[name])),'confidence':v.confidence_metrics(correct,all_s[name]),'selective_prediction':selectivity(y,p,all_s[name]),'error_decomposition':{'both_correct':int(correct.sum()),'verb_only_wrong':int(((p//N!=y//N)&(p%N==y%N)).sum()),'noun_only_wrong':int(((p//N==y//N)&(p%N!=y%N)).sum()),'both_wrong':int(((p//N!=y//N)&(p%N!=y%N)).sum())}}
    vectors={k:(a['action']['accuracy'],a['action']['macro_f1'],a['mean_video_internal_map']) for k,a in agg.items()};frontier=[k for k,a in vectors.items() if not any(all(x>=z for x,z in zip(b,a)) and any(x>z for x,z in zip(b,a)) for j,b in vectors.items() if j!=k)];duplicates=[[k,j] for k,j in combinations(all_p,2) if all_p[k]==all_p[j]]
    return {'pareto_frontier_diagnostic':frontier,'identical_eligible_predictions':duplicates,'eligible':len(y),'per_video':report,'aggregate':agg,'oracle_per_video':oracle_rows,'oracle_aggregate':{'eligible':len(y),**{k:{str(t):sum(r[k][str(t)] for r in oracle_rows.values()) for t in v.K} for k in ('action_topk','verb_topk','noun_topk')},'candidate_union_oracle':sum(r['candidate_union_oracle'] for r in oracle_rows.values())}}

def cached_features(records,duration,path,identity):
    # Local derived cache, checksum-verified and bound to original probability bytes and feature code.
    receipt=path.with_suffix('.json');hit=False
    if path.is_file() and receipt.is_file():
        r=read_json(receipt)
        if r.get('identity')==identity and r.get('sha256')==file_digest(path):
            with np.load(path,allow_pickle=False) as z:
                d={k:z[k] for k in z.files};d['duration']=float(d['duration']);d['windows']=d['windows'].tolist()
            require(d['ids'].shape==(len(records),80) and d['x'].shape==(len(records),80,9),'Invalid derived feature shape');hit=True
    if not hit:
        d=v.features(records,duration);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**d);os.replace(tmp,path);write_report(receipt,{'identity':identity,'sha256':file_digest(path)})
    return prepare(d),hit

def load(root):
    # Same historical parity and source/cache identity gates as v480, no raw video reads.
    p=read_json(root/'reports/v450/experiment/plan.json');require(canonical_sha(p)==v.PLAN_SHA,'Frozen v450 benchmark plan changed');sp=read_json(root/v.spatial.PLAN);require(canonical_sha(sp)==v.stageb.FROZEN_V340,'Frozen spatial plan changed');tp=read_json(root/v.third.PLAN);require(canonical_sha(tp)==sp['v320_plan_sha256'],'Third cache plan changed');ann=root/ANNOTATION_REL;require(file_digest(ann)==p['annotation_sha256']==sp['annotation_sha256'],'Annotation fingerprint mismatch');entries={x['entry']['video_id']:x for x in sp['videos']};require(set(entries)==set(v.VIDEOS),'Wrong cohort');data={};labels={};gt={};hits={}
    for vid in v.VIDEOS:
        row=entries[vid];e=row['entry'];require(e['role']=='additional_train' and tp['all_roles'][vid]=='additional_train' and e['media_sha256']==p['media_hashes'][vid],'Cache role/source mismatch');cp=v.cache.target(root,e,v.third.DIR);sha=file_digest(cp);require(sha==row['cache_sha256']==p['cache_hashes'][vid],'Cache fingerprint mismatch '+vid);records=v.cache.validate(read_json(cp),tp,e)
        identity={'cache_sha256':sha,'feature_sha256':file_digest(Path(v.__file__)),'implementation_sha256':file_digest(Path(__file__)),'numpy':np.__version__,'duration':e['duration']};data[vid],hits[vid]=cached_features(records,e['duration'],root/'reports/v490/features'/f'{vid}.npz',identity);gt[vid]=v.read_actions(ann,vid);labels[vid]=v.attach_labels(data[vid],gt[vid]);ok=labels[vid]>=0;require(int(ok.sum())==v.BASE_ELIGIBLE[v.VIDEOS.index(vid)] and int((data[vid]['ids'][ok,0]==labels[vid][ok]).sum())==v.BASE_COUNTS[v.VIDEOS.index(vid)],'Historical baseline parity failed '+vid);print('V490 cached features',vid,'reused' if hits[vid] else 'built',flush=True)
    require(file_digest(ann)==p['annotation_sha256'],'Annotation changed');return data,labels,gt,p,hits

def run(root,out):
    require(not out.exists(),'Output exists; choose new job');start=time.perf_counter();data,labels,gt,p,hits=load(root);out.mkdir(parents=True);memo={};folds={}
    for vid in sorted(data):folds[vid]=outer(data,labels,gt,vid,memo);print('V490 outer fold',vid,'selected',folds[vid]['selected_method'],flush=True)
    frozen={'status':'V490_NESTED_CV_FROZEN','implementation_sha256':file_digest(Path(__file__)),'feature_implementation_sha256':file_digest(Path(v.__file__)),'benchmark_plan_sha256':v.PLAN_SHA,'annotation_sha256':p['annotation_sha256'],'cache_hashes':p['cache_hashes'],'folds':folds,'automatic_promotion':False,'independent_test':False,'unique_training_subsets':len(memo),'feature_cache_hits':hits};write_report(out/'frozen.json',frozen);sha=file_digest(out/'frozen.json');r=score(data,labels,gt,read_json(out/'frozen.json'));require(file_digest(root/ANNOTATION_REL)==p['annotation_sha256'] and file_digest(out/'frozen.json')==sha,'Scoring inputs changed');r.update(status='V490_NESTED_DEVELOPMENT_CV_NO_PROMOTION',frozen_sha256=sha,elapsed_seconds=time.perf_counter()-start,automatic_promotion=False,independent_test=False,limitations=['Previously inspected participants, not independent test.','Fixed nonlinear feature expansion, small MLP and boosted stumps, no backbone training.','Factorized heads optimize candidate-group likelihood; not full-vocabulary classifiers.','Sequence confidence is local emission probability, not posterior of decoded path.','Correctness AUROC/AP and internal mAP, not official challenge metrics.','Feature cache is locally derived; hashes detect accidental corruption, not malicious rewrite of both files.']);write_report(out/'score.json',r)
    return {'status':r['status'],'eligible':r['eligible'],'oracle':r['oracle_aggregate'],'methods':{k:{'correct':a['correct'],'accuracy':a['action']['accuracy'],'macro_f1':a['action']['macro_f1'],'internal_map':a['mean_video_internal_map'],'confidence':a['confidence']} for k,a in r['aggregate'].items()},'selected_methods':{k:f['selected_method'] for k,f in folds.items()},'unique_training_subsets':len(memo),'feature_cache_hits':hits,'elapsed_seconds':r['elapsed_seconds'],'automatic_promotion':False,'independent_test':False}
