"""Cache-only guarded multimodal residual ranking; development CV, no promotion.
Hand proximity, box association and wrist displacement are proxies, not contact labels.
"""
from pathlib import Path
from collections import defaultdict
import re,time,math
import numpy as np
from . import advanced_v490 as a, learned_v480 as v, interaction_detection_v370 as det, semantic_summary_v380 as summ
from .epic_actions import read_class_map
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report,ANNOTATION_REL,participant
V,N=v.V,v.N
require=v.require
METHODS=('reference','equal_scale','factorized','context_residual','interaction_residual','interaction_guarded','interaction_strict')
TOP=20
ALIASES=(('cup','mug'),('fridge','refrigerator'),('cupboard','cabinet'),('tap','faucet'),('cutting board','chopping board'),('cloth','rag'),('stove','hob'),('coffee maker','coffee machine'),('cell phone','mobile phone','phone'))
FEATURES=('object_score','near_score','persistent_near','co_motion','hand_present','wrist_displacement','neighbor_object_score')

def norm(s):return ' '.join(re.sub(r'[^a-z0-9]+',' ',s.lower()).split())
def vocabulary(nouns):
    out=defaultdict(set)
    for k,row in nouns.items():
        names={norm(row['key']),*(norm(x) for x in row.get('instances',[]))}
        for group in ALIASES:
            if names.intersection(group):names.update(group)
        for name in names:out[name].add(k)
    return out

def center(box):return np.array([(box[0]+box[2])/2,(box[1]+box[3])/2])
def dist(a,b):return float(np.linalg.norm((np.asarray(a)-np.asarray(b))*[1.,.5625]))
def near(box,hands):
    if not hands:return 0.
    d=min(det.distance(h[k],box) for h in hands for k in (4,8,12,16,20));area=(box[2]-box[0])*(box[3]-box[1]);return max(0.,1-d/.08)*max(0.,1-area/.55)

def clean(objects):
    out=[]
    for o in sorted(objects,key=lambda z:(-z['score'],z['label'],z['box'])):
        if norm(o['label']) in ('person','hand'):continue
        if not any(norm(o['label'])==norm(z['label']) and det.iou(o['box'],z['box'])>=.5 for z in out):out.append(o)
    return out

def spatial(frames,object_frames=None):
    # Same-second association only, no asserted physical contact or stable hand identity.
    if object_frames is None:object_frames=frames
    require(len(frames)==len(object_frames)>0 and all(f['time']==o['time']==i for i,(f,o) in enumerate(zip(frames,object_frames))),'Interaction time grid mismatch')
    boxes=[clean(f['objects']) for f in object_frames];out=[]
    for i,(f,obs) in enumerate(zip(frames,boxes)):
        hands=f['hands'];prev=frames[i-1]['hands'] if i else [];wrist=max([min(dist(h[0],g[0]) for g in prev) for h in hands]+[0.]) if prev else 0.;rows=[]
        for o in obs:
            n=near(o['box'],hands);same=[];motion=0.
            if i:
                same=[z for z in boxes[i-1] if norm(z['label'])==norm(o['label']) and det.iou(z['box'],o['box'])>=.2]
                if same and hands and prev:
                    z=max(same,key=lambda z:det.iou(z['box'],o['box']));delta=center(o['box'])-center(z['box']);h=min(hands,key=lambda h:det.distance(h[8],o['box']));g=min(prev,key=lambda g:dist(h[0],g[0]));hd=np.asarray(h[0])-np.asarray(g[0]);motion=max(0.,1-dist(delta,hd)/.12)*min(1.,dist(delta,[0,0])/.06)*n
            score=float(o['score']);rows.append({'label':norm(o['label']),'score':score,'near':score*n,'persistent':score*n*float(bool(same)),'co_motion':score*motion})
        out.append({'time':i,'hand_present':float(bool(hands)),'wrist_displacement':min(1.,wrist/.2),'objects':rows})
    return out

def interaction_features(d,frames,nouns,object_frames=None):
    rows=spatial(frames,object_frames);mapping=vocabulary(nouns);q=np.zeros((len(d['ids']),N,7),np.float32);matched=0
    for i,w in enumerate(d['windows']):
        t=(w[0]+w[1])/2;idx=int(math.floor(t));idx=min(idx,len(rows)-1)
        if abs(rows[idx]['time']-t)>.76:continue
        r=rows[idx];q[i,:,4]=r['hand_present'];q[i,:,5]=r['wrist_displacement'];supported=False
        for o in r['objects']:
            for k in mapping.get(o['label'],()):
                q[i,k,:4]=np.maximum(q[i,k,:4],[o['score'],o['near'],o['persistent'],o['co_motion']]);supported=True
        matched+=int(supported)
        for j in (idx-1,idx+1):
            if 0<=j<len(rows):
                for o in rows[j]['objects']:
                    for k in mapping.get(o['label'],()):q[i,k,6]=max(q[i,k,6],o['score'])
    x=q[np.arange(len(q))[:,None],d['ids']%N];diag={'frames':len(rows),'anchors':len(q),'frames_with_hands':sum(bool(r['hand_present']) for r in rows),'frames_with_near_objects':sum(any(o['near']>0 for o in r['objects']) for r in rows),'frames_with_persistent_near_objects':sum(any(o['persistent']>0 for o in r['objects']) for r in rows),'frames_with_co_motion_proxy':sum(any(o['co_motion']>0 for o in r['objects']) for r in rows),'anchors_with_mapped_objects':matched,'anchors_with_candidate_object_support':int((x[...,0]*d['mask']).max(1).astype(bool).sum()),'anchors_with_candidate_near_support':int((x[...,1]*d['mask']).max(1).astype(bool).sum()),'contact_validated':False}
    return x,diag

def context(d):
    x=d['x'];return np.concatenate([x,np.tanh(x),x*d['interaction'][...,4:5],x*d['interaction'][...,5:6]],-1).astype(np.float32)
def design(d,with_interaction):
    if not with_interaction:return np.concatenate([d['x'],np.tanh(d['x'])],-1)
    z=d['interaction'];return np.concatenate([context(d),z,z[...,:4]*d['x'][...,7:8],z[...,:4]*d['x'][...,8:9]],-1)

def factor_scores(d,model):
    return np.where(d['mask'],v.log(d['base'])+.5*np.einsum('ijk,k->ij',d['expanded'],model['verb'])+.5*np.einsum('ijk,k->ij',d['expanded'],model['noun'])+.22*model['base']['prior'][d['ids']],-1e9)

def factor_fit(data,labels,ids):
    x,b,m,y,w,t,ix=a.training_arrays(data,labels,ids);w=a.weights(w,t);return {'base':v.train(data,labels,ids),'verb':a.factor_fit(x,b,m,ix,t,w,'verb'),'noun':a.factor_fit(x,b,m,ix,t,w,'noun')}

def hard_pairs(data,labels,ids,model,with_interaction):
    xs=[];ws=[];counts={}
    for k in ids:
        d=data[k];y=labels[k];z=factor_scores(d,model);feat=design(d,with_interaction);rank=np.argsort(-z,axis=1,kind='stable')[:,:TOP];pairs=[]
        for i in np.flatnonzero(y>=0):
            valid=rank[i,d['mask'][i,rank[i]]];hit=valid[d['ids'][i,valid]==y[i]]
            if not len(hit):continue
            neg=valid[d['ids'][i,valid]!=y[i]][:5]
            if len(neg):pairs.extend((feat[i,hit[0]]-feat[i,neg]).tolist())
        counts[k]=len(pairs)
        if pairs:xs.append(np.asarray(pairs));ws.append(np.full(len(pairs),1/len(pairs)))
    if not xs:return np.empty((0,design(data[ids[0]],with_interaction).shape[-1])),np.empty(0),counts
    x=np.concatenate(xs);w=np.concatenate(ws);return x,w/w.sum(),counts

def pair_fit(x,w):
    c=np.zeros(x.shape[1]);
    for _ in range(48):
        prob=1/(1+np.exp(np.clip(x@c,-30,30)));g=-(x.T@(w*prob))+.20*c;c=np.clip(c-.15*g,-1.,1.)
    return c

def fit(data,labels,ids):
    require(len(ids)==len(set(ids))==len({participant(k) for k in ids}),'Duplicate training participant');model=factor_fit(data,labels,ids);model['training']=list(ids);model['pairs']={}
    for name,flag in (('context',False),('interaction',True)):
        x,w,c=hard_pairs(data,labels,ids,model,flag);model[name]=pair_fit(x,w);model['pairs'][name]=c
    return model

def guarded(d,z,coef,with_interaction,max_gap,min_gain,require_support):
    ix=d['ids'];m=d['mask'];r=np.arange(len(ix));baseline=z.argmax(1);baseprob=v.softmax(z);rank=np.argsort(-z,axis=1,kind='stable')[:,:TOP];allowed=np.zeros_like(m);allowed[r[:,None],rank]=True;allowed &= m
    residual=np.clip(np.einsum('ijk,k->ij',design(d,with_interaction),coef),-.6,.6);zz=np.where(allowed,z+residual,-1e9);candidate=zz.argmax(1);gap=z[r,baseline]-z[r,candidate];gain=zz[r,candidate]-zz[r,baseline];change=(candidate!=baseline)&(gap<=max_gap)&(gain>=min_gain)
    if require_support:
        new=d['interaction'][r,candidate];old=d['interaction'][r,baseline];change &= (new[:,1]>0)|(new[:,0]>old[:,0])
    j=np.where(change,candidate,baseline);prob=np.where(change,v.softmax(np.where(m,z+residual,-1e9))[r,j],baseprob[r,j]);return ix[r,j],prob

def predict(d,model):
    z=factor_scores(d,model);r=np.arange(len(z));m=d['mask'];ix=d['ids'];out={}
    for name,s in (('reference',v.log(d['base'])),('equal_scale',v.log(d['equal'])),('factorized',z)):
        s=np.where(m,s,-1e9);j=s.argmax(1);out[name]=(ix[r,j],d['base'][r,j] if name=='reference' else v.softmax(s)[r,j])
    for name,flag,gap,gain,support in (('context_residual',False,.60,.03,False),('interaction_residual',True,.60,.03,False),('interaction_guarded',True,.35,.06,True),('interaction_strict',True,.18,.10,True)):
        out[name]=guarded(d,z,model['interaction' if flag else 'context'],flag,gap,gain,support)
    return out

def outer(data,labels,gt,held,memo):
    train=sorted(k for k in data if participant(k)!=participant(held));require(len(train)>=3 and len({participant(k) for k in data})==len(data),'Need one video per >=4 participants')
    def get(ids):
        key=tuple(sorted(ids))
        if key not in memo:memo[key]=fit(data,labels,key)
        return memo[key]
    inner={k:[] for k in METHODS};oof={k:[] for k in METHODS};folds=[]
    for val in train:
        ids=[k for k in train if k!=val];pred=predict(data[val],get(ids));ok=labels[val]>=0;require(ok.any(),'Empty validation labels')
        for k,(p,s) in pred.items():inner[k].append(a.metric(data[val],labels[val],gt[val],p,s,val));oof[k].append((s[ok],p[ok]==labels[val][ok]))
        folds.append({'validation':val,'training':ids})
    means={k:np.mean(r,axis=0).tolist() for k,r in inner.items()};util={k:float(np.dot(z,[.5,.3,.2])) for k,z in means.items()};selected=max(METHODS,key=lambda k:(util[k],-METHODS.index(k)))
    cals={k:v.calibrator(np.concatenate([s for s,h in rows]),np.concatenate([h for s,h in rows])) for k,rows in oof.items()};model=get(train);out=predict(data[held],model);pred={k:{'labels':p.tolist(),'raw_confidence':s.tolist(),'confidence':v.calibrated(s,cals[k]).tolist()} for k,(p,s) in out.items()};pred['selected']=pred[selected]
    return {'held_out':held,'training':train,'inner_folds':folds,'inner_mean_accuracy_f1_map':means,'inner_utility':util,'selected_method':selected,'calibration':cals,'hard_negative_pairs':model['pairs'],'compatibility_prior':model['base']['prior'].tolist(),'coefficients':{k:model[k].tolist() for k in ('context','interaction','verb','noun')},'predictions':pred}

def acquisition_queue(d,prediction,budget=32):
    """Label-free bounded future sampling. Low confidence and missing noun support first."""
    require(type(budget) is int and budget>=0,'Invalid acquisition budget');p=np.asarray(prediction['labels']);c=np.asarray(prediction['confidence']);hit=(d['ids']==p[:,None])&d['mask'];require(len(c)==len(p)==len(d['ids']) and hit.any(1).all(),'Invalid factor predictions');j=hit.argmax(1);r=np.arange(len(p));support=d['interaction'][r,j,1];times=[int(math.floor(sum(w)/2)) for w in d['windows']];priority=(1-c)*(.75+.25*(1-support));out=[]
    for i in np.argsort(-priority,kind='stable'):
        if len(out)>=budget:break
        if any(abs(times[i]-z['frame_second'])<3 for z in out):continue
        out.append({'anchor_index':int(i),'frame_second':times[i],'factorized_action_id':int(p[i]),'calibrated_correctness':float(c[i]),'near_support':float(support[i]),'priority':float(priority[i])})
    return out

def load(root):
    data,labels,gt,p,hits=a.load(root);npath=root/'datasets/epic_kitchens/annotations_source/EPIC_100_noun_classes.csv';require(file_digest(npath)==p['vocabulary'][1],'Noun vocabulary mismatch');nouns=read_class_map(npath);require(set(nouns)==set(range(N)),'Invalid noun vocabulary');diag={}
    for vid,d in data.items():
        path=root/det.R/('detections_'+vid+'.json');require(file_digest(path)==p['detector_hashes'][vid],'Frozen detector fingerprint mismatch '+vid);c=read_json(path);require(c['identity']=={'plan_sha256':summ.V370_PLAN,'media_sha256':p['media_hashes'][vid]} and canonical_sha(c['frames'])==c['frames_sha256'],'Detector identity mismatch '+vid);frames=det.validate_frames(c['frames'],d['duration']);d['interaction'],diag[vid]=interaction_features(d,frames,nouns);print('V500B cached interactions',vid,diag[vid],flush=True)
    require(file_digest(npath)==p['vocabulary'][1],'Noun vocabulary changed');return data,labels,gt,p,hits,diag

def score(data,labels,gt,frozen):
    # Same definitions as v500a, with matched factorized error counts.
    all_y=[];all_p={k:[] for k in METHODS+('selected',)};all_s={k:[] for k in all_p};maps={k:[] for k in all_p};per={};oracle={}
    from .action_eval import detection_metrics,validate_predictions
    for vid,f in frozen['folds'].items():
        d=data[vid];y=labels[vid];ok=y>=0;t=y[ok];all_y.extend(t.tolist());base=np.asarray(f['predictions']['reference']['labels'])[ok]==t;fac=np.asarray(f['predictions']['factorized']['labels'])[ok]==t;oracle[vid]=v.oracle(d,y);per[vid]={}
        for k,row in f['predictions'].items():
            p=np.asarray(row['labels'])[ok];s=np.asarray(row['confidence'])[ok];hit=p==t;all_p[k].extend(p.tolist());all_s[k].extend(s.tolist());mp=detection_metrics(gt[vid],validate_predictions(v.events(d,row['labels'],row['raw_confidence']),video_id=vid,duration=d['duration']))['mean_map'];maps[k].append(mp);per[vid][k]={'correct':int(hit.sum()),'accuracy':float(hit.mean()),'corrected':int((hit&~base).sum()),'introduced':int((base&~hit).sum()),'corrected_vs_factorized':int((hit&~fac).sum()),'introduced_vs_factorized':int((fac&~hit).sum()),'internal_map':mp}
    y=np.asarray(all_y);base=np.asarray(all_p['reference'])==y;agg={}
    for k,pr in all_p.items():
        p=np.asarray(pr);hit=p==y;agg[k]={'correct':int(hit.sum()),'corrected':int((hit&~base).sum()),'introduced':int((base&~hit).sum()),'action':v.class_metrics(y.tolist(),p.tolist()),'verb':v.class_metrics((y//N).tolist(),(p//N).tolist()),'noun':v.class_metrics((y%N).tolist(),(p%N).tolist()),'mean_video_internal_map':float(np.mean(maps[k])),'confidence':v.confidence_metrics(hit,all_s[k]),'selective_prediction':a.selectivity(y,p,all_s[k]),'error_decomposition':{'both_correct':int(hit.sum()),'verb_only_wrong':int(((p//N!=y//N)&(p%N==y%N)).sum()),'noun_only_wrong':int(((p//N==y//N)&(p%N!=y%N)).sum()),'both_wrong':int(((p//N!=y//N)&(p%N!=y%N)).sum())}}
    fb=np.asarray(all_p['factorized'])==y
    for k,pr in all_p.items():
        hit=np.asarray(pr)==y;agg[k]['corrected_vs_factorized']=int((hit&~fb).sum());agg[k]['introduced_vs_factorized']=int((fb&~hit).sum());agg[k]['changed_vs_factorized']=int((np.asarray(pr)!=np.asarray(all_p['factorized'])).sum())
    vectors={k:(r['action']['accuracy'],r['action']['macro_f1'],r['mean_video_internal_map']) for k,r in agg.items()};frontier=[k for k,z in vectors.items() if not any(all(x>=w for x,w in zip(b,z)) and any(x>w for x,w in zip(b,z)) for j,b in vectors.items() if j!=k)]
    return {'eligible':len(y),'aggregate':agg,'per_video':per,'oracle_per_video':oracle,'pareto_frontier_diagnostic':frontier}

def run(root,out):
    require(not out.exists(),'Output exists; choose new job');start=time.perf_counter();data,labels,gt,p,hits,diag=load(root);out.mkdir(parents=True);memo={};folds={}
    for vid in sorted(data):
        folds[vid]=outer(data,labels,gt,vid,memo);print('V500B outer fold',vid,'selected',folds[vid]['selected_method'],flush=True)
    frozen={'status':'V500B_NESTED_DEVELOPMENT_FROZEN','implementation_sha256':file_digest(Path(__file__)),'dependencies':{Path(x.__file__).name:file_digest(Path(x.__file__)) for x in (a,v,det,summ)},'benchmark_plan_sha256':v.PLAN_SHA,'annotation_sha256':p['annotation_sha256'],'cache_hashes':p['cache_hashes'],'detector_hashes':p['detector_hashes'],'noun_vocabulary_sha256':p['vocabulary'][1],'folds':folds,'interaction_diagnostics':diag,'optional_owl_acquisition_queue':{vid:acquisition_queue(data[vid],f['predictions']['factorized']) for vid,f in folds.items() if vid!='P30_101'},'feature_cache_hits':hits,'unique_training_subsets':len(memo),'automatic_promotion':False,'independent_test':False,'contact_validated':False,'gpu_inference_calls':0,'video_decodes':0,'video_encodes':0,'numpy':np.__version__};write_report(out/'frozen.json',frozen);sha=file_digest(out/'frozen.json');r=score(data,labels,gt,read_json(out/'frozen.json'));require(file_digest(root/ANNOTATION_REL)==p['annotation_sha256'] and file_digest(out/'frozen.json')==sha,'Scoring input changed')
    for vid in data:require(file_digest(root/det.R/('detections_'+vid+'.json'))==p['detector_hashes'][vid],'Detector changed during execution')
    r.update(status='V500B_NESTED_DEVELOPMENT_CV_NO_PROMOTION',frozen_sha256=sha,elapsed_seconds=time.perf_counter()-start,automatic_promotion=False,independent_test=False,limitations=['Five previously inspected participants, not independent test.','Legacy hand/object detections are matched across participants; no OWLv2 in cross-validation.','Proximity, persistence, wrist displacement and co-motion are geometric proxies, not verified contact or tracked identity.','Pairwise residual ranker uses in-sample training scores; inner validation and outer evaluation exclude their own labels.','NMS occurs after legacy detection truncation; no recovery of suppressed candidates.','Correctness AUROC/AP and internal temporal mAP are not official multiclass recognition metrics.']);write_report(out/'score.json',r)
    return {'status':r['status'],'eligible':r['eligible'],'methods':{k:{'correct':z['correct'],'accuracy':z['action']['accuracy'],'macro_f1':z['action']['macro_f1'],'internal_map':z['mean_video_internal_map'],'corrected_vs_factorized':z['corrected_vs_factorized'],'introduced_vs_factorized':z['introduced_vs_factorized'],'confidence':z['confidence']} for k,z in r['aggregate'].items()},'selected_methods':{k:f['selected_method'] for k,f in folds.items()},'interaction_diagnostics':diag,'unique_training_subsets':len(memo),'elapsed_seconds':r['elapsed_seconds'],'automatic_promotion':False,'independent_test':False}
