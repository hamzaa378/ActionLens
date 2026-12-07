"""Conservative chapter consolidation and separate boundary candidate. No GT in planning."""
import copy,math
from collections import Counter
from . import semantics_v430 as v, intelligence_v400 as prev, interaction_timeline_v360 as dense, semantic_summary_v380 as sem
require=prev.require
POLICY='hybrid_task'

def consolidate(cells,d,nouns,verbs):
    chapters=copy.deepcopy(v.activities(cells,d,nouns,verbs));i=1;changes=[]
    # Bridge only a brief low-confidence non-explicit task between two matching task groups.
    while i<len(chapters)-1:
        a,b,c=chapters[i-1:i+2]
        if a['group']==c['group']!='other' and b['group']!=a['group'] and b['end']-b['start']<=2 and b['mean_score']<.30 and c['end']-a['start']<=45:
            inner=[x for x in cells if x['start']<b['end'] and x['end']>b['start']];explicit=any(sem.label(verbs.get(x['verb_class'],{}).get('key','')) in v.CLEAN|v.PREP|v.COOK for x in inner)
            if not explicit:
                changes.append({'start':b['start'],'end':b['end'],'from':b['group'],'to':a['group']});mass=Counter();score=0.
                for x in cells:
                    dt=sem.overlap(a['start'],c['end'],x['start'],x['end'])
                    if dt:mass[dense.pair(x)]+=dt;score+=dt*x['confidence']
                p=mass.most_common(1)[0][0];merged={**a,'end':c['end'],'mean_score':score/(c['end']-a['start']),'dominant_action':f"{verbs.get(p[0],{}).get('key',str(p[0]))} / {nouns.get(p[1],{}).get('key',str(p[1]))}",'distinct_pairs':len(mass)};chapters[i-1:i+2]=[merged];i=max(1,i-1);continue
        i+=1
    for i,x in enumerate(chapters):x['id']=i
    return chapters,changes

def boundary_candidate(rows,motion):
    # Move only strong predicted transitions; original labels and anchor eligibility unchanged.
    out=copy.deepcopy(rows);changes=[]
    for a,b in zip(out,out[1:]):
        if dense.pair(a['candidate'])==dense.pair(b['candidate']) or min(a['candidate']['confidence'],b['candidate']['confidence'])<.5:continue
        t=a['end'];near=[x for x in motion if abs(x['time']-t)<=.65 and x.get('accepted',False)];near.sort(key=lambda x:(-x['residual'],abs(x['time']-t)))
        if not near or near[0]['residual']<.08:continue
        peak=near[0];other=[x['residual'] for x in motion if .65<abs(x['time']-t)<=1.6]
        if not other or peak['residual']-max(other)<.04:continue
        edge=round(max(a['start']+.25,min(b['end']-.25,t+max(-.2,min(.2,peak['time']-t)))),6)
        if abs(edge-t)<.01 or not a['start']+.25-1e-7<=edge<=b['end']-.25+1e-7:continue
        a['end']=b['start']=edge;changes.append({'before':t,'after':edge,'peak_time':peak['time'],'residual':peak['residual']})
    return out,changes

def hybrid(cells,d,ratio,nouns,verbs,chapters):
    # A deterministic bounded marginal utility selector, rewarding complete events and
    # both task and action diversity, while penalizing cuts and low-confidence clips.
    sem.validate_cells(cells,d);ends=[x['end'] for x in cells];seen=Counter();groups=Counter();covered=Counter();selected=[];remaining=d*ratio
    def describe(a,b):
        mass,conf,motion,interaction=sem.describe(cells,a,b,ends);g=Counter();ch=Counter()
        for i,x in enumerate(chapters):
            dt=sem.overlap(a,b,x['start'],x['end'])
            if dt:g[x['group']]+=dt;ch[i]+=dt
        return a,b,mass,conf,motion,interaction,g,ch
    pool=[describe(a,b) for a,b,*_ in sem.candidates(cells,d)]
    def score(x):
        a,b,m,c,mo,it,g,ch=x;dt=b-a;nov=sum(z/(1+seen[k]/3)**.5 for k,z in m.items())/dt;task=sum(z/(1+groups[k]/5)**.5 for k,z in g.items())/dt;whole=sum(z*z/(chapters[k]['end']-chapters[k]['start']) for k,z in ch.items())/dt;fresh=sum(z/(1+covered[k]/4)**.5 for k,z in ch.items())/dt;adjacent=any(abs(a-s['end'])<1e-7 or abs(b-s['start'])<1e-7 for s in selected)
        return .48*c+.18*nov+.10*task+.10*whole+.08*fresh+.04*mo+.02*it-.10/dt+.035*adjacent-.25*max(0,.3-c)
    def add(x):
        nonlocal remaining
        a,b,m,c,mo,it,g,ch=x;selected.append({'start':a,'end':b,'score':score(x)});remaining-=b-a;seen.update(m);groups.update(g);covered.update(ch)
    while remaining>=2.5-1e-8 and len(selected)<119:
        feasible=[x for x in pool if x[1]-x[0]<=remaining+1e-8]
        if not feasible:break
        x=max(feasible,key=lambda x:(round(score(x),12),x[1]-x[0],-x[0]));add(x);pool=[y for y in pool if sem.overlap(x[0],x[1],y[0],y[1])<1e-8]
    if remaining>=.5 and len(selected)<120:
        ordered=sorted(selected,key=lambda x:x['start']);choices=[]
        for a,b in zip([0.]+[x['end'] for x in ordered],[x['start'] for x in ordered]+[d]):
            length=min(remaining,b-a,10.)
            if length>=.5:
                for t in sorted({a,b-length,*[x['start'] for x in cells if a<=x['start']<=b-length]}):choices.append(describe(t,min(b,t+length)))
        if choices:add(max(choices,key=lambda x:(round(score(x),12),-x[0])))
    require(selected,'No feasible summary');segments=[]
    for s in sorted(selected,key=lambda x:x['start']):
        if segments and abs(segments[-1]['end']-s['start'])<1e-8:segments[-1]['end']=s['end']
        else:segments.append({'start':s['start'],'end':s['end']})
    return {'segments':segments,'decisions':selected,**prev.metrics(cells,segments,d,ratio),'task_groups_selected':sorted(groups),'chapters_touched':len(covered)}

def analyze(base,nouns,verbs,ratio,records,frames):
    r,rows=v.analyze(base,nouns,verbs,ratio,records,frames);d=base['duration'];cells=prev.cells_from(rows);ch,merges=consolidate(cells,d,nouns,verbs);shifted,adjustments=boundary_candidate(rows,base['motion']);r['verb_activities']=r['activities'];r['activities']=ch;r['chapter_consolidations']=merges;r['boundary_adjustments_v440']=adjustments;r['boundary_events']=dense.events(shifted,'candidate');r['plans'][POLICY]=hybrid(cells,d,ratio,nouns,verbs,ch);r['common_reference_metrics'][POLICY]=prev.metrics(prev.cells_from(base['reference_rows'],'reference'),r['plans'][POLICY]['segments'],d,ratio);r['limitations']+=['Hybrid selection and boundary shifts are separate experimental candidates. No recognition or existing policy changes.'];return r,rows
