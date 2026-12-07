"""Experimental sequence-level inference on cached TSM top-five probabilities.
No ground truth or changes to established recognition and summary policies.
"""
import math,copy
from . import adaptive_context_v210 as fusion, spatial_recognition_v340 as spatial
from . import interaction_timeline_v360 as dense, semantic_summary_v380 as sem
from .intelligence_v400 import nearest
require=dense.require
RULE={'min_ratio':.8,'margin_max':.12,'transition_penalty':.12,'object_weight':.08,'min_object_score':.2}

def sequence(rows,records,nouns,object_frames=()):
    require(rows and len(rows)==len(records),'Grid mismatch')
    require(all(math.isfinite(f['time']) and all(isinstance(o['label'],str) and math.isfinite(o['score']) and 0<=o['score']<=1 for o in f['objects']) for f in object_frames),'Invalid object evidence')
    options=[];utilities=[]
    for r,rec in zip(rows,records):
        top=fusion.top5(fusion.blend(fusion.probabilities(rec['probabilities']),spatial.TEMPORAL['long70']))
        require(rec['interval']==r['window'] and dense.pair(top[0])==dense.pair(r['reference']),'Reference mismatch')
        baseline=top[0];opts=[p for p in top if p['confidence']>=RULE['min_ratio']*baseline['confidence']] if baseline['confidence']-top[1]['confidence']<=RULE['margin_max'] else [baseline]
        obs=nearest(object_frames,r['center']) if object_frames else None
        objects=obs['objects'] if obs and abs(obs['time']-r['center'])<=.55 else []
        def value(p):
            n=nouns[p['noun_class']];aliases={sem.label(n['key']),*[sem.label(x) for x in n.get('instances',[])]}
            support=max([float(o['score']) for o in objects if sem.label(o['label']) in aliases and o['score']>=RULE['min_object_score']]+[0.])
            return math.log(max(1e-12,p['confidence']))+RULE['object_weight']*support
        options.append(opts);utilities.append([value(p) for p in opts])
    costs=utilities[0];back=[]
    for i in range(1,len(options)):
        new=[];parents=[]
        for p,u in zip(options[i],utilities[i]):
            choices=[c-RULE['transition_penalty']*(dense.pair(p)!=dense.pair(q)) for q,c in zip(options[i-1],costs)]
            k=max(range(len(choices)),key=lambda j:(choices[j],-j));parents.append(k);new.append(u+choices[k])
        back.append(parents);costs=new
    idx=max(range(len(costs)),key=lambda j:(costs[j],-j));path=[idx]
    for parents in reversed(back):idx=parents[idx];path.append(idx)
    out=copy.deepcopy(rows);changes=[]
    for i,(r,k) in enumerate(zip(out,reversed(path))):
        r['candidate']=options[i][k];r['changed']=dense.pair(r['candidate'])!=dense.pair(r['reference'])
        if r['changed']:changes.append(i)
    return out,changes
