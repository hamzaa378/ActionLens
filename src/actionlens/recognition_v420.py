"""Experimental recognition fusion; no annotations are consumed at inference."""
from collections import Counter
import math
import numpy as np
from . import adaptive_context_v210 as fusion, spatial_recognition_v340 as spatial
from . import interaction_detection_v370 as det, semantic_summary_v380 as sem
from .interaction_timeline_v360 import require, pair

# Frozen conservative settings. Scores remain uncalibrated original joint scores.
RULES={'margin_max':.12,'minimum_ratio':.8,'compatibility_weight':.12,'object_weight':.08,'temporal_weight':.08}

def fit_compatibility(actions):
    """Train-only smoothed pair counts; supply training split explicitly in caller."""
    counts=Counter((a.verb_class,a.noun_class) for a in actions)
    require(counts and all(0<=v<97 and 0<=n<300 for v,n in counts),'Invalid training classes')
    return {'pairs':{f'{v}:{n}':c for (v,n),c in sorted(counts.items())},'total':sum(counts.values())}

def compatibility(prior,v,n):
    if prior is None:return 0.
    c=prior['pairs'].get(f'{v}:{n}',0)
    # bounded frequency evidence, never zeroes unseen actions
    return math.log1p(c)/(math.log1p(max(prior['pairs'].values())))

def interaction_features(hand,box,score,streak=1):
    require(len(hand)==21 and all(len(p)==2 and all(det.unit(q) for q in p) for p in hand),'Invalid hand')
    require(len(box)==4 and all(det.unit(q) for q in box) and box[0]<box[2] and box[1]<box[3] and det.unit(score) and type(streak)==int and streak>=1,'Invalid box')
    a,b,c,d=box;center=((a+c)/2,(b+d)/2)
    distances=[det.distance(hand[i],box) for i in (4,8,12,16,20)]
    return [*distances,det.distance(hand[0],box),(c-a)*(d-b),c-a,d-b,score,min(streak,5)/5,math.hypot(hand[0][0]-center[0],hand[0][1]-center[1])]

def rerank(records,rows,nouns,observations,prior=None):
    """Rerank only cached top five; use bounded train prior, exact noun support,
    and agreement of neighboring original predictions. Never change high-margin rows."""
    require(len(records)==len(rows) and rows,'Grid mismatch');tops=[fusion.top5(fusion.blend(fusion.probabilities(r['probabilities']),spatial.TEMPORAL['long70'])) for r in records]
    from .intelligence_v400 import nearest
    out=[];changes=[]
    for i,(r,top) in enumerate(zip(rows,tops)):
        require(records[i]['interval']==r['window'] and pair(top[0])==pair(r['reference']),'Reference mismatch');base=top[0];chosen=base
        obs=nearest(observations,r['center']) if observations else None
        items=obs['observations'] if obs and abs(obs['time']-r['center'])<=1.1 else []
        def evidence(p):
            noun=nouns[p['noun_class']];aliases={sem.label(noun['key']),*[sem.label(x) for x in noun.get('instances',[])]}
            obj=max([float(o['support']) for o in items if sem.label(o['label']) in aliases]+[0.]);temp=sum(pair(tops[j][0])==pair(p) for j in (i-1,i+1) if 0<=j<len(tops))/2
            return p['confidence']+RULES['compatibility_weight']*compatibility(prior,*pair(p))+RULES['object_weight']*obj+RULES['temporal_weight']*temp
        if base['confidence']-top[1]['confidence']<=RULES['margin_max']:
            options=[p for p in top if p['confidence']>=RULES['minimum_ratio']*base['confidence']];chosen=max(options,key=evidence)
        if pair(chosen)!=pair(base):changes.append({'index':i,'reference':base,'candidate':chosen})
        out.append({**r,'candidate':chosen,'changed':pair(chosen)!=pair(base)})
    return out,changes
