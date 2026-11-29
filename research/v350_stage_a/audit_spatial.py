"""Read-only post-hoc audit of the frozen ActionLens v0.34 spatial pilot.
No model inference, model fitting, dataset acquisition, or policy promotion.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

BASE = 'center_long70'
PLAN = 'd6459c4fffcdf30c266ec65de1ed476baafcca0bc01f8d5cfc5e07f42b4cfd4e'
VIDEOS = ('P21_01', 'P22_103', 'P24_07', 'P28_111', 'P30_101')
POLICIES = tuple(sorted(['center_4s','center_2s','center_long70','panorama_4s','panorama_2s','panorama_long70','multiscale_4s','multiscale_2s','multiscale_long70','noun_spatial_long70']))
STRATA = ('lt_2s','2_to_4s','gt_4s')
FLAGS = ('weights_updated','development_labels_scored','automatic_promotion','independent_test','temporal_map_measured')
COUNT_KEYS = ('eligible','correct','verb_correct','noun_correct','top5_correct','corrected','introduced','net_correct')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def count(x, name):
    require(type(x) is int and x >= 0, f'{name}: invalid count')
    return x

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def baseline_for(policy):
    if policy.startswith('center_'):
        return policy
    return 'center_' + policy.rsplit('_', 1)[1]

def validate(r):
    require(r['status'] == 'TRAIN_SPATIAL_COMPLETE_NO_PROMOTION', 'Unexpected report status')
    require(r['plan_sha256'] == PLAN, 'Unexpected frozen plan fingerprint')
    for flag in FLAGS:
        require(r.get(flag) is False, f'Unexpected flag: {flag}')
    vs = r['per_video']
    require(set(vs) == set(VIDEOS), 'Unexpected cohort')
    require(set(r['aggregate']) == set(POLICIES), 'Unexpected aggregate policies')
    for vid in VIDEOS:
        v = vs[vid]
        require(v['anchors'] == 64, f'{vid}: unexpected anchor count')
        require(isinstance(v['receipt_sha256'], str) and len(v['receipt_sha256']) == 64 and all(c in '0123456789abcdef' for c in v['receipt_sha256']), f'{vid}: invalid receipt fingerprint')
        replay = v['center_replay']
        require(0 <= replay['max_abs'] <= .0001 and replay['top1_changes'] == 0 and replay['top5_set_changes'] == 0, f'{vid}: center replay failed')
        require(math.isfinite(v['elapsed_seconds']) and v['elapsed_seconds'] >= 0, f'{vid}: invalid runtime')
        m = v['metrics']
        require(set(m) == set(POLICIES), f'{vid}: policy mismatch')
        b = m[BASE]
        for p in POLICIES:
            x = m[p]; n = count(x['eligible'], 'eligible')
            require(0 < n <= 64 and n == b['eligible'], f'{vid}/{p}: eligibility mismatch')
            for k in ('correct','verb_correct','noun_correct','top5_correct','corrected','introduced'):
                require(count(x[k],k) <= n, f'{vid}/{p}: {k} exceeds eligible')
            require(x['top5_correct'] >= x['correct'], f'{vid}/{p}: invalid top5')
            require(abs(x['agreement']-x['correct']/n) <= 1e-6, f'{vid}/{p}: inconsistent agreement')
            require(set(x['skipped']) == {'unannotated','ambiguous_gt'}, f'{vid}/{p}: skip categories')
            require(x['skipped'] == b['skipped'] and sum(count(z,'skip') for z in x['skipped'].values()) + n == 64, f'{vid}/{p}: skip accounting')
            expected = baseline_for(p)
            require(x['baseline'] == expected, f'{vid}/{p}: wrong matched baseline')
            bc = m[expected]['correct']
            require(x['corrected'] <= n-bc and x['introduced'] <= bc, f'{vid}/{p}: impossible corrections')
            require(x['net_correct'] == x['corrected'] - x['introduced'] == x['correct']-bc, f'{vid}/{p}: inconsistent net corrections')
            if p == expected:
                require(x['corrected'] == x['introduced'] == 0, f'{vid}/{p}: self baseline changed')
            ds = x['duration_strata']
            require(set(ds) == set(STRATA), f'{vid}/{p}: stratum mismatch')
            for st in STRATA:
                require(0 <= count(ds[st]['correct'],'stratum correct') <= count(ds[st]['eligible'],'stratum eligible'), 'Impossible stratum counts')
                require(ds[st]['eligible'] == b['duration_strata'][st]['eligible'], f'{vid}/{p}: stratum eligibility mismatch')
            require(sum(z['eligible'] for z in ds.values()) == n and sum(z['correct'] for z in ds.values()) == x['correct'], f'{vid}/{p}: stratum accounting')
    for p in POLICIES:
        ag = r['aggregate'][p]
        for k in COUNT_KEYS:
            require(ag[k] == sum(vs[v]['metrics'][p][k] for v in VIDEOS), f'{p}: aggregate mismatch: {k}')
        require(abs(ag['agreement'] - ag['correct']/ag['eligible']) <= 1e-6, f'{p}: aggregate agreement mismatch')
        for sign,key in [(1,'participants_improved'),(-1,'participants_worsened')]:
            require(ag[key] == sum(sign*vs[v]['metrics'][p]['net_correct'] > 0 for v in VIDEOS), f'{p}: aggregate participant mismatch')
    return vs

def lopo(vs, min_gain):
    folds=[]
    for hold in VIDEOS:
        train = [v for v in VIDEOS if v != hold]
        scores = {p:sum(vs[v]['metrics'][p]['correct'] for v in train) for p in POLICIES}
        best = min(POLICIES, key=lambda p:(-scores[p],p!=BASE,p))
        if scores[best]-scores[BASE] < min_gain:
            best=BASE
        m=vs[hold]['metrics']; b=m[BASE]; x=m[best]
        folds.append({'held_out_video':hold,'selected_policy':best,'other_four_gain':scores[best]-scores[BASE],'eligible':b['eligible'],'baseline_correct':b['correct'],'selected_correct':x['correct'],'held_out_net':x['correct']-b['correct']})
    return {'minimum_other_four_gain':min_gain,'folds':folds,'eligible':sum(x['eligible'] for x in folds),'baseline_correct':sum(x['baseline_correct'] for x in folds),'selected_correct':sum(x['selected_correct'] for x in folds),'net_correct':sum(x['held_out_net'] for x in folds)}

def analyze(r):
    vs=validate(r)
    ag=r['aggregate']; b=ag[BASE]; n=b['eligible']
    policies=[]; strata=[]; participants=[]
    for p in POLICIES:
        a=ag[p]; matched=baseline_for(p)
        policies.append({'policy':p,'eligible':n,'correct':a['correct'],'agreement':a['correct']/n,'delta_vs_current_pp':100*(a['correct']-b['correct'])/n,'matched_center':matched,'matched_corrected':a['corrected'],'matched_introduced':a['introduced'],'matched_net':a['net_correct'],'top5_correct':a['top5_correct'],'verb_correct':a['verb_correct'],'noun_correct':a['noun_correct']})
        for st in STRATA:
            ss=[vs[v]['metrics'][p]['duration_strata'][st] for v in VIDEOS]
            nb=sum(x['eligible'] for x in ss); cor=sum(x['correct'] for x in ss)
            bc=sum(vs[v]['metrics'][BASE]['duration_strata'][st]['correct'] for v in VIDEOS)
            strata.append({'policy':p,'duration':st,'eligible':nb,'correct':cor,'agreement':cor/nb if nb else None,'baseline_correct':bc,'net_vs_current':cor-bc})
        for v in VIDEOS:
            x=vs[v]['metrics'][p]; y=vs[v]['metrics'][BASE]
            participants.append({'video':v,'policy':p,'eligible':x['eligible'],'correct':x['correct'],'current_correct':y['correct'],'net_vs_current':x['correct']-y['correct']})
    return {'status':'POSTHOC_TRAIN_DIAGNOSTIC_COMPLETE_NO_PROMOTION','source_plan_sha256':PLAN,'current_reference_policy':BASE,'sampled_anchors':sum(vs[v]['anchors'] for v in VIDEOS),'eligible':n,'skipped':{k:sum(vs[v]['metrics'][BASE]['skipped'][k] for v in VIDEOS) for k in ('unannotated','ambiguous_gt')},'elapsed_seconds':sum(vs[v]['elapsed_seconds'] for v in VIDEOS),'policies':sorted(policies,key=lambda p:(-p['correct'],p['policy']!=BASE,p['policy'])),'duration_strata':strata,'participant_comparison':participants,'lopo_exploratory':[lopo(vs,1),lopo(vs,2)],'recommendation':'RETAIN_CENTER_LONG70_REFERENCE_PENDING_NEW_PARTICIPANTS','limitations':['Post-hoc analysis of five previously examined training participants; not an independent evaluation.','Duration strata use ground-truth duration; they are diagnostic, not inference-time routing rules.','Paired correction counts are available only relative to each matched center baseline; comparisons to center_long70 are aggregate count differences, not paired tests.','Receipt fingerprints are checked for format only; underlying cached prediction files and media are not independently verified.','No model weights, development labels, or temporal localization metrics are accessed.'],**{f:False for f in FLAGS}}

def write_csv(path, rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='New directory, must not already exist')
    args=p.parse_args()
    raw=args.input.read_bytes(); r=json.loads(raw.decode('utf-8-sig')); result=analyze(r)
    result['source_report_sha256']=sha(raw)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for key in ('policies','duration_strata','participant_comparison'):
        write_csv(args.output/(key+'.csv'),result[key])
    for setting in result['lopo_exploratory']:
        write_csv(args.output/f"lopo_gain{setting['minimum_other_four_gain']}.csv",setting['folds'])
    print(result['status'])
    print(f"Eligible: {result['eligible']}; baseline {r['aggregate'][BASE]['correct']}/{result['eligible']}")
    for setting in result['lopo_exploratory']:
        print(f"LOPO gain>={setting['minimum_other_four_gain']}: {setting['selected_correct']}/{setting['eligible']} (net {setting['net_correct']:+d})")
    print(result['recommendation']); print(f'Output: {args.output.resolve()}')

if __name__=='__main__':
    main()
