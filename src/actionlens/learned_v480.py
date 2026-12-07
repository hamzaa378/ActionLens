"""CPU-only cached recognition. Nested participant-disjoint development CV; no promotion."""
from pathlib import Path
from collections import Counter
import time, math
import numpy as np
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report,ANNOTATION_REL,participant,CohortError
from . import expanded_cache_v260 as cache, third_cache_v320 as third, spatial_recognition_v340 as spatial, adaptive_spatial_v350 as stageb
from .adaptive_context_v210 import probabilities,blend
from .epic_actions import read_actions
from .performance_v110 import _gt_alignment
from .action_eval import detection_metrics,validate_predictions

PLAN_SHA='e133380719287b685fd664efc4943186b99487d92050418e68e3fe1de85c8f9f'
VIDEOS=('P21_01','P22_103','P24_07','P28_111','P30_101')
BASE_COUNTS=(152,336,415,381,246)
BASE_ELIGIBLE=(462,574,669,596,450)
METHODS=('reference','equal_scale','compatibility','learned','learned_compatibility')
K=(1,5,10,20,50)
V,N=97,300

def require(ok,msg):
    if not ok:raise CohortError(msg)

def log(x):return np.log(np.maximum(x,1e-12))
def order(a,k):return np.argsort(-a,kind='stable')[:k]
def softmax(z):
    a=np.exp(z-np.max(z,axis=1,keepdims=True));return a/a.sum(axis=1,keepdims=True)

def features(records,duration):
    """Candidate universe frozen without labels; no pixels or model imports."""
    require(len(records)==len(cache.grid(duration,1.)),'Grid coverage mismatch')
    ps=np.asarray([np.concatenate(p,axis=0) for r in records for p in probabilities(r['probabilities'])]).reshape(len(records),3,V+N)
    vs,ns=ps[:,:,:V],ps[:,:,V:];weights=np.array([.7,.2,.1]);vm=weights@vs;nm=weights@ns
    ids=[]; masks=[];fs=[];base=[];equal=[];verb_top=[];noun_top=[];windows=[]
    for i,(r,w) in enumerate(zip(records,cache.grid(duration,1.))):
        require(r['interval']==list(w),'Grid mismatch');windows.append(list(w))
        j=vs[i,:,:,None]*ns[i,:,None,:];j=j.reshape(3,V*N);b=.7*j[0]+.2*j[1]+.1*j[2];eq=j.mean(axis=0)
        ix=np.concatenate([order(b,50),*(order(x,10) for x in j)])
        mask=np.array([True]*len(ix));seen=set()
        for k,x in enumerate(ix):
            if int(x) in seen:mask[k]=False
            seen.add(int(x))
        v,n=ix//N,ix%N;lp=log(b[ix]);neigh=[q for q in (i-1,i+1) if 0<=q<len(records)] or [i]
        cv=vm[neigh].mean(axis=0);cn=nm[neigh].mean(axis=0)
        # Shared coefficients, no class IDs, no annotations in features.
        f=np.column_stack([lp/8,*(log(j[s,ix])-lp for s in range(3)),log(eq[ix])-lp,
            log(cv[v])-log(vm[i,v]),log(cn[n])-log(nm[i,n]),log(vm[i,v])/5,log(nm[i,n])/5])
        ids.append(ix);masks.append(mask);fs.append(np.clip(f,-6,6));base.append(b[ix]);equal.append(eq[ix]);verb_top.append(order(vm[i],50));noun_top.append(order(nm[i],50))
    return {'duration':duration,'windows':windows,'ids':np.asarray(ids),'mask':np.asarray(masks),'x':np.asarray(fs,dtype=np.float32),'base':np.asarray(base),'equal':np.asarray(equal),'verb_top':np.asarray(verb_top),'noun_top':np.asarray(noun_top)}

def attach_labels(data,gt):
    y=[]
    for a,b in data['windows']:
        g,_=_gt_alignment({'window_start':a,'window_end':b},gt)
        if g is None:y.append(-1)
        else:
            require(0<=g.verb_class<V and 0<=g.noun_class<N,'Invalid annotation class');y.append(g.verb_class*N+g.noun_class)
    return np.asarray(y,dtype=np.int32)

def train(data,labels,train_ids):
    require(len(set(train_ids))==len(train_ids) and train_ids,'Invalid training groups')
    X=[];B=[];M=[];Y=[];counts=np.zeros(V*N);sample_counts={}
    for vid in train_ids:
        d=data[vid];y=labels[vid];eligible=y>=0;counts+=np.bincount(y[eligible],minlength=V*N)
        hit=(d['ids']==y[:,None])&d['mask']&eligible[:,None];keep=hit.any(axis=1);sample_counts[vid]=int(keep.sum())
        X.append(d['x'][keep]);B.append(log(d['base'][keep]));M.append(d['mask'][keep]);Y.append(hit[keep])
    require(sum(sample_counts.values())>0,'No candidate-supported training labels')
    x=np.concatenate(X).astype(np.float64);b=np.concatenate(B);m=np.concatenate(M);y=np.concatenate(Y)
    # Fit a small residual conditional-softmax ranker, with L2 and clipped coefficients.
    # Each training participant gets equal total weight.
    wts=np.concatenate([np.full(n,1/max(1,n)) for n in sample_counts.values()]);wts/=wts.sum()
    coef=np.zeros(x.shape[-1]);
    for _ in range(32):
        z=np.where(m,b+np.einsum('ijk,k->ij',x,coef),-1e9);p=softmax(z)
        grad=np.einsum('ij,ijk->k',(p-y)*wts[:,None],x)+.12*coef
        coef=np.clip(coef-.12*grad,-1.5,1.5)
    # Smoothed log compatibility relative to independent class frequencies.
    c=counts.reshape(V,N);total=c.sum();pv=(c.sum(axis=1)+1)/(total+V);pn=(c.sum(axis=0)+1)/(total+N);expected=pv[:,None]*pn[None,:]
    prior=np.clip(log((c+50*expected)/(total+50))-log(expected),-2,2).ravel()
    return {'coef':coef,'prior':prior,'training_ids':list(train_ids),'candidate_supported_training':sample_counts}

def predict(d,model):
    b=log(d['base']);e=log(d['equal']);prior=.22*model['prior'][d['ids']];res=np.einsum('ijk,k->ij',d['x'],model['coef']);out={}
    for name,z in zip(METHODS,(b,e,b+prior,b+res,b+res+prior)):
        z=np.where(d['mask'],z,-1e9);i=np.argmax(z,axis=1);r=np.arange(len(i));conf=d['base'][r,i] if name=='reference' else softmax(z)[r,i]
        out[name]=(d['ids'][r,i],conf)
    return out

def calibrator(scores,correct):
    # Train-only Platt scaling on inner out-of-fold top-label correctness.
    s=np.clip(np.asarray(scores),1e-6,1-1e-6);y=np.asarray(correct,dtype=float);x=np.column_stack([np.ones(len(s)),log(s)-log(1-s)])
    if len(y)==0:return [0.,1.]
    w=np.array([math.log((y.sum()+1)/(len(y)-y.sum()+1)),0.]);
    for _ in range(20):
        p=1/(1+np.exp(-np.clip(x@w,-30,30)));g=x.T@(p-y)+np.array([.01*w[0],w[1]]);h=x.T@(x*(p*(1-p))[:,None])+np.diag([.01,1.]);w-=np.linalg.solve(h,g);w=np.clip(w,-20,20)
    return w.tolist()

def calibrated(scores,w):
    s=np.clip(scores,1e-6,1-1e-6);return 1/(1+np.exp(-np.clip(w[0]+w[1]*(log(s)-log(1-s)),-30,30)))

def outer_fold(data,labels,held):
    ids=sorted(data);train_ids=[v for v in ids if participant(v)!=participant(held)]
    require(len(train_ids)>=3 and len({participant(v) for v in ids})==len(ids),'Require one video per >=4 distinct participants')
    inner={name:[] for name in METHODS};oof={name:[] for name in METHODS};details=[]
    for val in train_ids:
        fit_ids=[v for v in train_ids if participant(v)!=participant(val)];model=train(data,labels,fit_ids);pred=predict(data[val],model);valid=labels[val]>=0;require(valid.any(),'Empty validation labels')
        for name,(p,s) in pred.items():
            hit=p[valid]==labels[val][valid];inner[name].append(float(hit.mean()));oof[name].append((s[valid],hit))
        details.append({'validation':val,'training':fit_ids})
    means={k:float(np.mean(v)) for k,v in inner.items()};selected=max(METHODS,key=lambda k:(means[k],-METHODS.index(k)))
    cals={k:calibrator(np.concatenate([a for a,b in v]),np.concatenate([b for a,b in v])) for k,v in oof.items()};model=train(data,labels,train_ids);out=predict(data[held],model)
    result={k:{'labels':p.tolist(),'raw_confidence':s.tolist(),'confidence':calibrated(s,cals[k]).tolist()} for k,(p,s) in out.items()};result['selected']=result[selected]
    return {'held_out':held,'training':train_ids,'inner_folds':details,'inner_mean_accuracy':means,'selected_method':selected,'calibration':cals,'coefficients':model['coef'].tolist(),'candidate_supported_training':model['candidate_supported_training'],'predictions':result}

def class_metrics(y,p):
    # Fixed denominator: all GT-supported classes in this evaluation, same across variants.
    gt=Counter(y);pr=Counter(p);tp=Counter(a for a,b in zip(y,p) if a==b);P=[];R=[];F=[];rows=[]
    for k in sorted(gt):
        a=tp[k]/pr[k] if pr[k] else 0.;b=tp[k]/gt[k];f=2*a*b/(a+b) if a+b else 0.;P.append(a);R.append(b);F.append(f);rows.append({'class':int(k),'support':gt[k],'predicted':pr[k],'precision':a,'recall':b,'f1':f})
    return {'accuracy':sum(tp.values())/len(y),'macro_precision':float(np.mean(P)),'macro_recall':float(np.mean(R)),'macro_f1':float(np.mean(F)),'weighted_f1':sum(r['support']*r['f1'] for r in rows)/len(y),'gt_classes':len(gt),'predictions_outside_gt_classes':sum(n for k,n in pr.items() if k not in gt),'per_class':rows,'confusion':[{'truth':int(a),'prediction':int(b),'count':n} for (a,b),n in sorted(Counter(zip(y,p)).items())]}

def confidence_metrics(y,s):
    y=np.asarray(y,dtype=int);s=np.asarray(s,dtype=float);pos=int(y.sum());neg=len(y)-pos;order=np.argsort(-s,kind='stable');ys=y[order];ss=s[order];ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:])+1,len(s)];tp=np.cumsum(ys)[ends-1];fp=ends-tp;auc=ap=None
    if pos and neg:
        tpr=np.r_[0,tp/pos];fpr=np.r_[0,fp/neg];auc=float(np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2));ap=float(np.sum(np.diff(tpr)*tp/ends))
    bins=np.minimum(9,(s*10).astype(int));ece=sum(float(np.sum(bins==i))/len(y)*abs(float(s[bins==i].mean()-y[bins==i].mean())) for i in range(10) if np.any(bins==i))
    return {'correctness_auroc':auc,'correctness_average_precision':ap,'brier':float(np.mean((s-y)**2)),'ece_10':ece,'positive_correct':pos,'negative_incorrect':neg}

def oracle(d,y):
    valid=y>=0;truth=y[valid];ix=d['ids'][valid];v,n=truth//N,truth%N;return {'eligible':len(truth),'action_topk':{str(k):int((ix[:,:k]==truth[:,None]).any(axis=1).sum()) for k in K},'verb_topk':{str(k):int((d['verb_top'][valid,:k]==v[:,None]).any(axis=1).sum()) for k in K},'noun_topk':{str(k):int((d['noun_top'][valid,:k]==n[:,None]).any(axis=1).sum()) for k in K},'candidate_union_oracle':int(((ix==truth[:,None])&d['mask'][valid]).any(axis=1).sum())}

def events(d,p,s):
    centers=[sum(w)/2 for w in d['windows']];edges=[0.]+[round((a+b)/2,6) for a,b in zip(centers,centers[1:])]+[d['duration']];out=[]
    for a,b,k,c in zip(edges,edges[1:],p,s):
        if out and out[-1]['verb_class']==k//N and out[-1]['noun_class']==k%N:out[-1]['end']=b;out[-1]['mass']+=(b-a)*c
        else:out.append({'start':a,'end':b,'verb_class':k//N,'noun_class':k%N,'mass':(b-a)*c})
    for e in out:e['confidence']=round(e.pop('mass')/(e['end']-e['start']),8)
    return out

def score(data,labels,gt,frozen):
    report={};all_y=[];all_p={k:[] for k in METHODS+('selected',)};all_s={k:[] for k in all_p};maps={k:[] for k in all_p};oracle_rows={}
    for vid,f in frozen['folds'].items():
        d=data[vid];y=labels[vid];valid=y>=0;t=y[valid];all_y.extend(t.tolist());oracle_rows[vid]=oracle(d,y);r={};base=np.asarray(f['predictions']['reference']['labels'])[valid]==t
        for name,p in f['predictions'].items():
            pred=np.asarray(p['labels'])[valid];s=np.asarray(p['confidence'])[valid];hit=pred==t;all_p[name].extend(pred.tolist());all_s[name].extend(s.tolist());m=detection_metrics(gt[vid],validate_predictions(events(d,p['labels'],p['raw_confidence']),video_id=vid,duration=d['duration']))['mean_map'];maps[name].append(m)
            r[name]={'correct':int(hit.sum()),'accuracy':float(hit.mean()),'corrected':int((hit&~base).sum()),'introduced':int((base&~hit).sum()),'internal_map':m}
        report[vid]=r
    y=np.asarray(all_y);agg={}
    for name,pr in all_p.items():
        p=np.asarray(pr);correct=p==y;b=np.asarray(all_p['reference'])==y;agg[name]={'correct':int(correct.sum()),'corrected':int((correct&~b).sum()),'introduced':int((b&~correct).sum()),'action':class_metrics(y.tolist(),p.tolist()),'verb':class_metrics((y//N).tolist(),(p//N).tolist()),'noun':class_metrics((y%N).tolist(),(p%N).tolist()),'mean_video_internal_map':float(np.mean(maps[name])),'confidence':confidence_metrics(correct,all_s[name]),'error_decomposition':{'both_correct':int(correct.sum()),'verb_only_wrong':int(((p//N!=y//N)&(p%N==y%N)).sum()),'noun_only_wrong':int(((p//N==y//N)&(p%N!=y%N)).sum()),'both_wrong':int(((p//N!=y//N)&(p%N!=y%N)).sum())}}
    return {'eligible':len(y),'per_video':report,'aggregate':agg,'oracle_per_video':oracle_rows,'oracle_aggregate':{'eligible':len(y),**{k:{str(t):sum(r[k][str(t)] for r in oracle_rows.values()) for t in K} for k in ('action_topk','verb_topk','noun_topk')},'candidate_union_oracle':sum(r['candidate_union_oracle'] for r in oracle_rows.values())}}

def load(root):
    p=read_json(root/'reports/v450/experiment/plan.json');require(canonical_sha(p)==PLAN_SHA,'Frozen v450 benchmark plan changed');sp=read_json(root/spatial.PLAN);require(canonical_sha(sp)==stageb.FROZEN_V340,'Frozen spatial plan changed');third_plan=read_json(root/third.PLAN);require(canonical_sha(third_plan)==sp['v320_plan_sha256'],'Third cache plan changed');ann=root/ANNOTATION_REL;require(file_digest(ann)==p['annotation_sha256']==sp['annotation_sha256'],'Annotation fingerprint mismatch');entries={x['entry']['video_id']:x for x in sp['videos']};require(set(entries)==set(VIDEOS),'Wrong cohort');data={};labels={};gt={}
    for vid in VIDEOS:
        row=entries[vid];e=row['entry'];require(e['role']=='additional_train' and third_plan['all_roles'][vid]=='additional_train' and e['media_sha256']==p['media_hashes'][vid],'Cache role/source mismatch');cp=cache.target(root,e,third.DIR);require(file_digest(cp)==row['cache_sha256']==p['cache_hashes'][vid],'Cache fingerprint mismatch '+vid);records=cache.validate(read_json(cp),third_plan,e);data[vid]=features(records,e['duration']);gt[vid]=read_actions(ann,vid);labels[vid]=attach_labels(data[vid],gt[vid]);valid=labels[vid]>=0;require(int(valid.sum())==BASE_ELIGIBLE[VIDEOS.index(vid)] and int((data[vid]['ids'][valid,0]==labels[vid][valid]).sum())==BASE_COUNTS[VIDEOS.index(vid)],'Historical baseline parity failed '+vid);print('V480 verified cached features',vid,flush=True)
    require(file_digest(ann)==p['annotation_sha256'],'Annotation changed');return data,labels,gt,p

def run(root,out):
    require(not out.exists(),'Output exists; choose new job');start=time.perf_counter();data,labels,gt,p=load(root);out.mkdir(parents=True);folds={}
    for vid in VIDEOS:
        folds[vid]=outer_fold(data,labels,vid);print('V480 outer fold',vid,'selected',folds[vid]['selected_method'],flush=True)
    frozen={'status':'V480_NESTED_CV_FROZEN','implementation_sha256':file_digest(Path(__file__)),'benchmark_plan_sha256':PLAN_SHA,'annotation_sha256':p['annotation_sha256'],'cache_hashes':p['cache_hashes'],'folds':folds,'automatic_promotion':False,'independent_test':False};write_report(out/'frozen.json',frozen);sha=file_digest(out/'frozen.json');result=score(data,labels,gt,read_json(out/'frozen.json'));require(file_digest(root/ANNOTATION_REL)==p['annotation_sha256'] and file_digest(out/'frozen.json')==sha,'Scoring inputs changed');result.update(status='V480_NESTED_DEVELOPMENT_CV_NO_PROMOTION',frozen_sha256=sha,elapsed_seconds=time.perf_counter()-start,automatic_promotion=False,independent_test=False,limitations=['Previously inspected five training participants; nested participant-disjoint development CV, not an untouched test.','TSM frozen; its original training participant exposure not excluded.','AUROC and average precision measure top-label correctness, not multiclass recognition AUROC/AUPRC.','Macro metrics use fixed GT-supported classes; internal mAP is not official.','Candidate oracle is a diagnostic upper bound, not achieved accuracy.']);write_report(out/'score.json',result);return {'status':result['status'],'eligible':result['eligible'],'oracle':result['oracle_aggregate'],'methods':{k:{'correct':r['correct'],'accuracy':r['action']['accuracy'],'macro_f1':r['action']['macro_f1'],'internal_map':r['mean_video_internal_map'],'confidence':r['confidence']} for k,r in result['aggregate'].items()},'selected_methods':{k:v['selected_method'] for k,v in folds.items()},'elapsed_seconds':result['elapsed_seconds'],'automatic_promotion':False,'independent_test':False}
