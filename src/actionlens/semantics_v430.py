"""Verb-aware task proxies; historical task policy remains unchanged."""
from collections import Counter
import bisect, copy
from . import semantic_activity_v410 as old, intelligence_v400 as prev, studio_v420 as prior
from . import semantic_summary_v380 as sem, interaction_timeline_v360 as dense
require=prev.require
POLICY='verb_task'
CLEAN={'wash','scrub','rinse','wipe','clean','dry','sweep'}
PREP={'cut','slice','chop','peel','grate','spread','mix','knead'}
COOK={'cook','fry','boil','bake','grill','roast'}

def group(c,nouns,verbs):
    v=sem.label(verbs.get(c['verb_class'],{}).get('key',''))
    if v in CLEAN:return 'cleaning'
    if v in PREP:return 'food_preparation'
    if v in COOK:return 'cooking'
    return old.noun_group(c['noun_class'],nouns)

def activities(cells,duration,nouns,verbs):
    sem.validate_cells(cells,duration);out=[]
    for c in cells:
        g=group(c,nouns,verbs);dt=c['end']-c['start'];p=dense.pair(c)
        if out and out[-1]['group']==g and c['end']-out[-1]['start']<=45:
            x=out[-1];x['end']=c['end'];x['mass'][p]+=dt;x['confidence_mass']+=dt*c['confidence']
        else:out.append({'start':c['start'],'end':c['end'],'group':g,'mass':Counter({p:dt}),'confidence_mass':dt*c['confidence']})
    for i,x in enumerate(out):
        p=x['mass'].most_common(1)[0][0];x['id']=i;x['mean_score']=x.pop('confidence_mass')/(x['end']-x['start']);x['dominant_action']=f"{verbs.get(p[0],{}).get('key',str(p[0]))} / {nouns.get(p[1],{}).get('key',str(p[1]))}";x['distinct_pairs']=len(x.pop('mass'))
    return out

def task_summary(cells,duration,ratio,nouns,verbs):
    """Deterministic task coverage + confidence + action novelty, no annotation input."""
    sem.validate_cells(cells,duration);require(.05<=ratio<=.30,'Ratio must be 5–30%');chapters=activities(cells,duration,nouns,verbs);ends=[c['end'] for c in cells];ce=[c['end'] for c in chapters];seen=Counter();seen_group=Counter();seen_chapter=Counter();selected=[];remaining=duration*ratio
    def make(a,b):
        m,conf,mot,it=sem.describe(cells,a,b,ends);groups=Counter();ch=Counter();i=bisect.bisect_right(ce,a)
        while i<len(chapters) and chapters[i]['start']<b:
            x=chapters[i];d=sem.overlap(a,b,x['start'],x['end']);ch[i]+=d;groups[x['group']]+=d;i+=1
        return a,b,m,conf,mot,it,groups,ch
    pool=[make(a,b) for a,b,*_ in sem.candidates(cells,duration)]
    def value(x):
        a,b,m,c,mo,it,g,ch=x;dt=b-a;nov=sum(v/(1+seen[k]/3)**.5 for k,v in m.items())/dt;gn=sum(v/(1+seen_group[k]/6)**.5 for k,v in g.items())/dt;coverage=sum(v/(1+seen_chapter[k]/3)**.5 for k,v in ch.items())/dt;whole=sum(v*v/(chapters[k]['end']-chapters[k]['start']) for k,v in ch.items())/dt
        parts={'confidence':c,'action_novelty':nov,'task_novelty':gn,'chapter_coverage':coverage,'chapter_completeness':whole,'motion':mo,'interaction':it,'cut_cost':-1/dt}
        score=.43*c+.17*nov+.12*gn+.11*coverage+.12*whole+.03*mo+.02*it-.10/dt-.25*max(0.,.3-c);return score,parts
    def add(x):
        nonlocal remaining
        a,b,m,_,_,_,g,ch=x;s,parts=value(x);selected.append({'start':a,'end':b,'score':s,'components':parts});remaining-=b-a;seen.update(m);seen_group.update(g);seen_chapter.update(ch)
    while remaining>=2.5-1e-8 and len(selected)<119:
        feasible=[x for x in pool if x[1]-x[0]<=remaining+1e-8]
        if not feasible:break
        x=max(feasible,key=lambda x:(round(value(x)[0],12),x[1]-x[0],-x[0]));add(x);pool=[p for p in pool if sem.overlap(x[0],x[1],p[0],p[1])<1e-8]
    if remaining>=.5 and len(selected)<120:
        ordered=sorted(selected,key=lambda x:x['start']);choices=[]
        for a,b in zip([0.]+[x['end'] for x in ordered],[x['start'] for x in ordered]+[duration]):
            length=min(remaining,b-a,10.)
            if length<.5:continue
            for start in sorted({a,b-length,*[c['start'] for c in cells if a<=c['start']<=b-length]}):choices.append(make(start,min(b,start+length)))
        if choices:add(max(choices,key=lambda x:(round(value(x)[0],12),-x[0])))
    require(selected,'No feasible summary');segments=[]
    for s in sorted(selected,key=lambda x:x['start']):
        if segments and abs(segments[-1]['end']-s['start'])<1e-8:segments[-1]['end']=s['end']
        else:segments.append({'start':s['start'],'end':s['end']})
    return {'segments':segments,'decisions':selected,**prev.metrics(cells,segments,duration,ratio),'task_groups_selected':sorted(seen_group),'chapters_touched':len(seen_chapter)}

def analyze(base,nouns,verbs,ratio,records,frames):
    # Fixed v420 reranker, no learned prior or experimental neural checkpoint.
    r=prior.analyze(base,nouns,verbs,ratio,records,None,frames)
    rows,changes=prior.rec.rerank(records,base['rows'],nouns,r['observations']);require(changes==r['recognition_changes'],'Reranker replay mismatch')
    for row in rows:
        o=prev.nearest(r['observations'],row['center']) if r['observations'] else None
        n=nouns[row['candidate']['noun_class']];aliases={sem.label(n['key']),*[sem.label(x) for x in n.get('instances',[])]}
        row['interaction']=max([x['support'] for x in o['observations'] if sem.label(x['label']) in aliases]+[0.]) if o and abs(o['time']-row['center'])<=1.1 else 0.
    cells=prev.cells_from(rows);ref=prev.cells_from(base['reference_rows'],'reference');d=base['duration']
    r['noun_activities']=r['activities'];r['activities']=activities(cells,d,nouns,verbs)
    r['plans'][POLICY]=task_summary(cells,d,ratio,nouns,verbs)
    r['common_reference_metrics'][POLICY]=prev.metrics(ref,r['plans'][POLICY]['segments'],d,ratio)
    r['limitations']+=['Verb-aware groups are fixed task proxies, not validated task recognition. Historical adaptive choice is unchanged.']
    return r,rows
