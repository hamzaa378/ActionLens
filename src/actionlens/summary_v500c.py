"""Frozen-recognition semantic summary planning; no annotation-dependent selection."""
from collections import Counter
from pathlib import Path
import math,time,bisect
from .training_cohort_v160 import file_digest,read_json,write_report,ANNOTATION_REL
from .epic_actions import read_actions
from .dense_localization_v230 import grid
DURATIONS={'P21_01':692.949,'P22_103':793.856,'P24_07':911.488,'P28_111':764.117,'P30_101':628.651}
FROZEN_SHA='359965574e382cd6837ba790459afb669905255ba86364020c5d0b46c4f72a9d'
OLD_SHA='a4835caa59d596453802781a24680b8d2a57042dbbfc9d45cdf0dd019e5c4d7d'
PLAN_SHA='e133380719287b685fd664efc4943186b99487d92050418e68e3fe1de85c8f9f'
ANN_SHA='2d692435e217a3fb199e094d034ac051ddcd685f97e7b83f444c12183d53f162'
METHODS=('uniform','confidence','semantic_factorized','continuity_factorized','semantic_equal_scale','semantic_consensus')
EPS=1e-8

def require(ok,msg):
    if not ok:raise ValueError(msg)
def overlap(a,b,c,d):return max(0.,min(b,d)-max(a,c))
def timeline(d,p,other):
    w=grid(d,1.);c=[sum(x)/2 for x in w];e=[0.]+[round((a+b)/2,6) for a,b in zip(c,c[1:])]+[d];n=len(w)
    require(len(p['labels'])==len(p['confidence'])==len(other['labels'])==n,'Anchor count mismatch');out=[]
    for a,b,k,s,t in zip(e,e[1:],p['labels'],p['confidence'],other['labels']):
        require(type(k)==int and type(t)==int and 0<=k<29100 and 0<=t<29100 and math.isfinite(s) and 0<=s<=1 and b>a,'Invalid prediction');out.append((a,b,k,float(s),float(k==t)))
    return out
def events(rows):
    out=[]
    for a,b,k,s,g in rows:
        if out and out[-1][2]==k:out[-1]=(out[-1][0],b,k)
        else:out.append((a,b,k))
    return out
def object_episodes(rows):
    """Contiguous shared-noun action groups; not verified human task labels."""
    out=[]
    for a,b,k in events(rows):
        noun=k%300
        if out and out[-1]['noun_class']==noun:
            out[-1]['end']=b;out[-1]['action_count']+=1
        else:out.append(dict(start=a,end=b,noun_class=noun,action_count=1))
    return out

def merge(spans):
    out=[]
    for a,b in sorted(spans):
        require(math.isfinite(a) and math.isfinite(b) and b>a,'Invalid span')
        require(not out or a>=out[-1][1]-EPS,'Overlap')
        if out and a<=out[-1][1]+EPS:out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return out
def validate(s,d,target=None):
    require(s and all(math.isfinite(a) and math.isfinite(b) and 0<=a<b<=d+EPS for a,b in s) and all(b<=c+EPS for (a,b),(c,e) in zip(s,s[1:])),'Invalid intervals')
    if target is not None:require(abs(sum(b-a for a,b in s)-target)<1e-6,'Budget mismatch')
def describe(rows,ev,ends,ee,a,b,d):
    p=Counter();v=Counter();n=Counter();c=g=w=0.;l=b-a
    for x,y,k,s,t in rows[bisect.bisect_right(ends,a):bisect.bisect_left(ends,b)+1]:
        dt=overlap(a,b,x,y);p[k]+=dt;v[k//300]+=dt;n[k%300]+=dt;c+=dt*s;g+=dt*t
    for x,y,k in ev[bisect.bisect_right(ee,a):bisect.bisect_left(ee,b)+1]:
        dt=overlap(a,b,x,y);w+=dt*dt/(y-x)
    return (a,b,p,v,n,c/l,g/l,w/l,[overlap(a,b,d*i/4,d*(i+1)/4) for i in range(4)])
def candidates(rows,ev,d):
    edges=[0.]+[r[1] for r in rows];eb=sorted({0.,d,*[e[0] for e in ev],*[e[1] for e in ev]});spans=set()
    for a in edges[:-1]:
        for l in (3.,5.,8.):
            t=min(d,a+l);j=bisect.bisect_left(eb,t);b=min(eb[max(0,j-1):min(len(eb),j+1)],key=lambda x:(abs(x-t),x))
            if not 2.5<=b-a<=10:b=t
            if 2.5<=b-a<=10:spans.add((a,b))
    spans.update((a,b) for a,b,k in ev if 2.5<=b-a<=10);return sorted(spans)
def select(rows,d,mode,ratio=.15):
    require(0<ratio<=.5 and d>=1,'Invalid ratio');target=d*ratio;ev=events(rows);ends=[x[1] for x in rows];ee=[x[1] for x in ev]
    if mode=='uniform':
        s=[(d*(i+.5)/4-target/8,d*(i+.5)/4+target/8) for i in range(4)];validate(s,d,target);return s
    require(mode in ('confidence','semantic','continuity','consensus'),'Unknown policy');pool=[describe(rows,ev,ends,ee,a,b,d) for a,b in candidates(rows,ev,d)];selected=[];seen=Counter();sv=Counter();sn=Counter();sq=[0.]*4;remain=target
    def score(x):
        a,b,p,v,n,c,g,w,q=x;l=b-a
        if mode=='confidence':return c
        nov=sum(t/math.sqrt(1+seen[k]/2) for k,t in p.items())/l;verb=sum(t/math.sqrt(1+sv[k]/4) for k,t in v.items())/l;noun=sum(t/math.sqrt(1+sn[k]/4) for k,t in n.items())/l;quarter=sum(t/(1+sq[i]/max(target/8,.1)) for i,t in enumerate(q))/l;adj=any(abs(a-y)<EPS or abs(b-x)<EPS for x,y in selected)
        if mode=='continuity':return .35*c+.16*nov+.08*verb+.08*noun+.10*quarter+.23*w+.07*adj-.30/l
        if mode=='consensus':return .35*c+.20*nov+.08*verb+.08*noun+.10*quarter+.13*w+.06*g+.025*adj-.10/l
        return .40*c+.22*nov+.09*verb+.09*noun+.10*quarter+.10*w+.025*adj-.10/l
    def add(x):
        nonlocal remain
        a,b,p,v,n,c,g,w,q=x;selected.append((a,b));remain-=b-a;seen.update(p);sv.update(v);sn.update(n)
        for i in range(4):sq[i]+=q[i]
    while remain>=2.5-EPS:
        feasible=[x for x in pool if x[1]-x[0]<=remain+EPS]
        if not feasible:break
        x=max(feasible,key=lambda x:(round(score(x),12),x[1]-x[0],-x[0]));add(x);pool=[y for y in pool if overlap(x[0],x[1],y[0],y[1])<=EPS]
    while remain>EPS:
        s=merge(selected);gaps=[(a,b) for a,b in zip([0.]+[b for a,b in s],[a for a,b in s]+[d]) if b-a>EPS];require(gaps,'No budget gap');choices=[]
        for a,b in gaps:
            l=min(remain,b-a);starts={a,b-l};starts.update(x for x,y,k,c,g in rows if a<x<b-l)
            for t in starts:
                z=describe(rows,ev,ends,ee,t,t+l,d);adj=any(abs(t-y)<EPS or abs(t+l-x)<EPS for x,y in s);choices.append((adj,score(z),-t,z))
        add(max(choices,key=lambda x:x[:3])[3])
    s=merge(selected);validate(s,d,target);return s
def metrics(rows,s,d):
    validate(s,d);ev=events(rows);total=sum(b-a for a,b in s);p=Counter();c=g=0.;mass=[]
    for x,y,k,t,u in rows:
        dt=sum(overlap(a,b,x,y) for a,b in s);p[k]+=dt;c+=dt*t;g+=dt*u
    for x,y,k in ev:mass.append(sum(overlap(a,b,x,y) for a,b in s)/(y-x))
    cuts=sum(any(x+EPS<t<y-EPS for x,y,k in ev) for a,b in s for t in (a,b));active=[k for k,v in p.items() if v>=.5-EPS]
    return dict(selected_seconds=total,target_seconds=d*.15,continuous_runs=len(s),mean_confidence=c/total,recognizer_agreement_fraction=g/total,distinct_pairs=len(active),distinct_verbs=len({k//300 for k in active}),distinct_nouns=len({k%300 for k in active}),predicted_events=len(ev),predicted_events_half_covered=sum(x>=.5-EPS for x in mass),predicted_events_fully_covered=sum(x>=1-EPS for x in mass),cuts_inside_predicted_events=cuts,covered_quarters=sum(any(overlap(a,b,d*i/4,d*(i+1)/4)>EPS for a,b in s) for i in range(4)))
def plan_all(frozen,old):
    require(frozen['benchmark_plan_sha256']==PLAN_SHA and frozen['annotation_sha256']==ANN_SHA and set(frozen['folds'])==set(old)==set(DURATIONS),'Wrong lineage');out={}
    for vid,d in DURATIONS.items():
        f=frozen['folds'][vid];require(f['held_out']==vid and set(f['training'])==set(DURATIONS)-{vid},'Invalid fold');p=f['predictions'];fac=timeline(d,p['factorized'],p['equal_scale']);eq=timeline(d,p['equal_scale'],p['factorized']);plans={}
        for name,rows,mode in [('uniform',fac,'uniform'),('confidence',fac,'confidence'),('semantic_factorized',fac,'semantic'),('continuity_factorized',fac,'continuity'),('semantic_equal_scale',eq,'semantic'),('semantic_consensus',fac,'consensus')]:plans[name]=select(rows,d,mode)
        for name in ('reference','hybrid_task'):plans['historical_'+name]=merge([(x['start'],x['end']) for x in old[vid][name]])
        out[vid]={'duration':d,'recognition_events':[dict(start=a,end=b,verb_class=k//300,noun_class=k%300) for a,b,k in events(fac)],'object_episodes':object_episodes(fac),'plans':{k:{'segments':[dict(start=a,end=b) for a,b in s],**metrics(fac,s,d)} for k,s in plans.items()}};print('V500C planned',vid,flush=True)
    return dict(status='V500C_FROZEN_PLANS_NO_PROMOTION',ratio=.15,recognition_frozen_sha256=FROZEN_SHA,historical_plans_sha256=OLD_SHA,benchmark_plan_sha256=PLAN_SHA,implementation_sha256=file_digest(Path(__file__)),videos=out,automatic_promotion=False,independent_test=False,human_validated=False)
def aggregate(plans,truth=None):
    agg={};per={}
    for vid,x in plans['videos'].items():
        d=x['duration'];per[vid]={}
        for name,r in x['plans'].items():
            z={k:v for k,v in r.items() if k!='segments'};s=[(a['start'],a['end']) for a in r['segments']];validate(s,d,d*.15 if name in METHODS else None)
            if truth is not None:
                g=truth[vid];require(g and all(a.end<=d+.25 for a in g),'Annotation duration mismatch');hits=[sum(overlap(a,b,t.start,t.end) for a,b in s) for t in g];z.update(annotation_count=len(g),annotations_half_covered=sum(h+EPS>=(t.end-t.start)*.5 for h,t in zip(hits,g)),annotation_duration_coverage=sum(hits)/sum(t.end-t.start for t in g))
            per[vid][name]=z
    for name in next(iter(per.values())):
        rows=[x[name] for x in per.values()];agg[name]={k:sum(r[k] for r in rows) for k in ('selected_seconds','target_seconds','continuous_runs','predicted_events_half_covered','predicted_events_fully_covered','cuts_inside_predicted_events')};agg[name].update({k:sum(r[k] for r in rows)/len(rows) for k in ('mean_confidence','recognizer_agreement_fraction','distinct_pairs','distinct_verbs','distinct_nouns','covered_quarters')})
        if truth is not None:agg[name].update(annotation_count=sum(r['annotation_count'] for r in rows),annotations_half_covered=sum(r['annotations_half_covered'] for r in rows),mean_annotation_duration_coverage=sum(r['annotation_duration_coverage'] for r in rows)/len(rows))
    return dict(aggregate=agg,per_video=per,human_summary_f1=None,automatic_promotion=False,independent_test=False,limitations=['Five previously inspected participants. Predicted diversity/completeness and annotation overlap are proxies, not human summary quality.','Historical controls retain original near-15% budgets; six new policies use exact 15%.','Common structural metrics use factorized predictions, including equal-scale plans.','No learned human-importance model, verified contact, sub-anchor localization or independent test.'])
def run(root,out,frozen_path=None):
    start=time.perf_counter();require(not out.exists(),'Output exists');frozen_path=frozen_path or root/'reports/v500b/nested_20261207_214841_993/frozen.json';old_path=root/'reports/v450/experiment/local_summary_plans.json';ann=root/ANNOTATION_REL
    require(file_digest(frozen_path)==FROZEN_SHA,'Frozen V500B evidence mismatch; use original run');require(file_digest(old_path)==OLD_SHA,'Historical summary plan mismatch');require(file_digest(ann)==ANN_SHA,'Annotation mismatch')
    plans=plan_all(read_json(frozen_path),read_json(old_path));out.mkdir(parents=True);write_report(out/'frozen_plans.json',plans);sha=file_digest(out/'frozen_plans.json');score=aggregate(read_json(out/'frozen_plans.json'),{v:read_actions(ann,v) for v in DURATIONS});require(file_digest(ann)==ANN_SHA and file_digest(frozen_path)==FROZEN_SHA and file_digest(old_path)==OLD_SHA and file_digest(out/'frozen_plans.json')==sha,'Inputs changed')
    score.update(status='V500C_DEVELOPMENT_SUMMARY_NO_PROMOTION',frozen_plans_sha256=sha,elapsed_seconds=time.perf_counter()-start,gpu_inference_calls=0,video_decodes=0,video_encodes=0,model_fits=0);write_report(out/'score.json',score);return {k:v for k,v in score.items() if k!='per_video'}
