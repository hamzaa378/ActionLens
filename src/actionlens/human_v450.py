"""Aggregate already collected blind ratings, rejecting duplicate reviewer/plan pairs."""
from collections import defaultdict
from statistics import mean,median
from .interaction_timeline_v360 import require
DIMS=('relevance','completeness','coherence','low_redundancy','audio_continuity')

def aggregate(reports):
    require(reports,'No ratings');seen=set();by_plan={};values=defaultdict(list);pairs=defaultdict(list)
    for r in reports:
        require(r['status']=='HUMAN_PREVIEW_RATINGS_COLLECTED_NOT_INDEPENDENT' and isinstance(r['reviewer'],str) and r['reviewer'] and isinstance(r['plan_sha256'],str) and len(r['plan_sha256'])==64,'Invalid rating receipt');key=(r['reviewer'],r['plan_sha256']);require(key not in seen,'Duplicate reviewer/plan');seen.add(key);rows=r['ratings'];require('reference' in rows and rows,'Reference rating required');names=set(rows)
        require(r['plan_sha256'] not in by_plan or by_plan[r['plan_sha256']]==names,'Inconsistent policy set for same plan');by_plan[r['plan_sha256']]=names
        for policy,x in rows.items():
            require(set(x)==set(DIMS) and all(type(x[d])==int and 1<=x[d]<=5 for d in DIMS),'Invalid ratings')
            for d in DIMS:values[policy,d].append(x[d]);pairs[policy,d].append(x[d]-rows['reference'][d])
    return {'status':'V450_BLIND_PREVIEW_AGGREGATE_NOT_INDEPENDENT','reviewer_plan_pairs':len(seen),'unique_reviewers':len({a for a,b in seen}),'unique_plans':len(by_plan),'policies':{p:{d:{'n':len(values[p,d]),'mean':mean(values[p,d]),'median':median(values[p,d]),'paired_mean_delta_vs_reference':mean(pairs[p,d])} for d in DIMS} for p in sorted({p for p,d in values})},'automatic_promotion':False,'limitations':'Descriptive paired preview ratings only; source seeking approximate; independence and rater identity not authenticated. No statistical significance claimed.'}
