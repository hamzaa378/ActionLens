"""Participant-cluster bootstrap, descriptive on the inspected training cohort."""
import random,math
from collections import defaultdict
from .training_cohort_v160 import canonical_sha,file_digest,read_json,write_report
from .interaction_timeline_v360 import require
from .intelligence_v400 import verify

def bootstrap(per,draws=10000,seed=460):
    require(type(draws)==int and 100<=draws<=100000,'Invalid bootstrap draws');groups=defaultdict(list)
    for vid,row in per.items():
        n=row['eligible'];require(type(n)==int and n>0,'Invalid count');groups[vid.split('_')[0]].append(row)
    keys=sorted(groups);require(len(keys)>=2,'Require multiple participants');rng=random.Random(seed);samples={k:[] for k in ('candidate','sequence','temporal_only')}
    def delta(rows,k):
        def correct(r):return r['correct']['candidate'] if k=='candidate' else r[k]['correct']
        return 100*sum(correct(r)-r['correct']['reference'] for r in rows)/sum(r['eligible'] for r in rows)
    allrows=[r for k in keys for r in groups[k]]
    for _ in range(draws):
        rows=[r for k in rng.choices(keys,k=len(keys)) for r in groups[k]]
        for k in samples:samples[k].append(delta(rows,k))
    out={}
    for k,values in samples.items():
        values.sort();out[k]={'delta_pp':delta(allrows,k),'percentile_95_interval_pp':[values[int(.025*(draws-1))],values[int(.975*(draws-1))]],'positive_participants':sum(delta(groups[p],k)>0 for p in keys),'negative_participants':sum(delta(groups[p],k)<0 for p in keys)}
    return {'status':'DESCRIPTIVE_TRAINING_COHORT_CLUSTER_BOOTSTRAP','participants':len(keys),'draws':draws,'seed':seed,'variants':out,'independent_test':False,'automatic_promotion':False,'limitations':'Only five previously inspected participants; percentile intervals are exploratory, not independent generalization or formal significance.'}

def run(folder,out):
    require(not out.exists(),'Output exists');h=verify(folder);r=read_json(folder/'report.json');p=read_json(folder/'plan.json');require(r['plan_sha256']==canonical_sha(p) and r['status']=='TRAIN_V450_COMPLETE_NO_PROMOTION','Invalid benchmark lineage');result=bootstrap(r['per_video_recognition']);result['source_report_sha256']=h['report.json'];write_report(out,result);return result
