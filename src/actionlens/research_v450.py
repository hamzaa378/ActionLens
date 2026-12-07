"""Explicit multi-objective comparisons, no annotation-driven production selection."""
from .interaction_timeline_v360 import require
import math

PROXY={'mean_confidence':1,'mean_distinct_pairs':1,'total_continuous_runs':-1}
ANNOTATED={'annotations_half_covered':1,'mean_annotation_duration_coverage':1,'total_continuous_runs':-1}

def frontier(metrics,objectives):
    require(metrics and objectives and all(v in (-1,1) for v in objectives.values()),'Invalid objectives')
    names=sorted(metrics);values={n:tuple(metrics[n][k]*direction for k,direction in objectives.items()) for n in names}
    require(all(math.isfinite(x) for v in values.values() for x in v),'Nonfinite objectives')
    return [n for n in names if not any(all(x>=y for x,y in zip(values[m],values[n])) and any(x>y for x,y in zip(values[m],values[n])) for m in names if m!=n)]

def tradeoffs(metrics):
    # Equal scaled objective weights are a diagnostic only; never used to select production policy.
    f=frontier(metrics,PROXY);normalized={}
    for n in f:
        vals=[]
        for k,d in PROXY.items():
            x=[d*row[k] for row in metrics.values()];span=max(x)-min(x);vals.append((d*metrics[n][k]-min(x))/span if span else 1.)
        normalized[n]=sum(vals)/len(vals)
    return {'proxy_frontier':f,'annotation_frontier':frontier(metrics,ANNOTATED),'proxy_equal_weight_diagnostic':normalized,'automatic_promotion':False,'scope':'Previously inspected cohort; annotation frontier is retrospective, not a selection policy. Proxy normalization is cohort-dependent.'}
