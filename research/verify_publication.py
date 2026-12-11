"""Audit the published snapshot; no third-party dependencies or data required."""
import hashlib,json,math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
def load(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def close(a,b):return math.isclose(a,b,rel_tol=0,abs_tol=1e-10)
def verify_metrics():
    count=0; summary_checks=0
    for version in ('0.48.0','0.49.0','0.50A','0.50B','0.50D'):
        s=load(f'research/findings/v{version}/native_score.json')
        for name,a in s['aggregate'].items():
            for dim in ('action','verb','noun'):
                v=a[dim]; t=Counter();p=Counter();d=Counter()
                for row in v['confusion']:
                    x,y,c=row['truth'],row['prediction'],row['count'];require(type(c)==int and c>0,'Invalid confusion count');t[x]+=c;p[y]+=c
                    if x==y:d[x]+=c
                n=sum(t.values());require(n==s['eligible'],(version,name,dim,'eligible'))
                f={x:2*d[x]/(t[x]+p[x]) for x in t}
                vals={'accuracy':sum(d.values())/n,'macro_precision':sum(d[x]/p[x] if p[x] else 0 for x in t)/len(t),'macro_recall':sum(d[x]/t[x] for x in t)/len(t),'macro_f1':sum(f.values())/len(t),'weighted_f1':sum(t[x]*f[x] for x in t)/n}
                for k,val in vals.items():require(close(v[k],val),(version,name,dim,k));count+=1
    for version in ('0.50C','0.50D'):
        s=load(f'research/findings/v{version}/native_score.json');s=s if version=='0.50C' else s['summary']
        for name,a in s['aggregate'].items():
            rows=[r[name] for r in s['per_video'].values()]
            for k in ('selected_seconds','target_seconds','continuous_runs','predicted_events_half_covered','predicted_events_fully_covered','cuts_inside_predicted_events','annotation_count','annotations_half_covered'):
                require(close(a[k],sum(r[k] for r in rows)),(version,name,k));summary_checks+=1
            for k in ('mean_confidence','recognizer_agreement_fraction','distinct_pairs','distinct_verbs','distinct_nouns','covered_quarters','mean_annotation_duration_coverage'):
                field='annotation_duration_coverage' if k=='mean_annotation_duration_coverage' else k
                require(close(a[k],sum(r[field] for r in rows)/len(rows)),(version,name,k));summary_checks+=1
            if not name.startswith('historical_'):require(close(a['selected_seconds'],a['target_seconds']),(version,name,'budget'))
    return count,summary_checks

def verify():
    m=load('PUBLICATION_MANIFEST.json');paths=set()
    for r in m['files']:
        n=r['path'];p=ROOT/n;require(n not in paths and not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(ROOT),'Invalid publication path: '+n);paths.add(n)
        require(p.stat().st_size==r['size_bytes'] and digest(p)==r['sha256'],'Publication hash mismatch: '+n)
    retired=load('research/reproduction/retired_legacy_files.json')['retired'];require(all(not (ROOT/r['path']).exists() for r in retired),'Retired files present')
    upstream=load('research/reproduction/upstream_v050d_hf2_release_manifest.json')['files']; changes=set(m['modified_upstream_paths']);retired_paths={r['path'] for r in retired}
    for r in upstream:
        if r['path'] not in retired_paths|changes:require(digest(ROOT/r['path'])==r['sha256'],'Unchanged upstream mismatch: '+r['path'])
    index=load('research/reproduction/v050_evidence_index.json');prov=load('research/findings/PROVENANCE.json');pchecks=0
    for r in prov:
        require(digest(ROOT/r['published_path'])==r['publication_sha256'],'Provenance mismatch: '+r['published_path']);pchecks+=1
    for e in index:
        p=ROOT/f'research/findings/v0.50{e["stage"]}/native_score.json';require(digest(p)==e['entries']['score.json'],'Native score hash mismatch')
    d=load('research/findings/v0.50D/native_score.json');p=load('research/findings/v0.50D/frozen_protocol.json');require(d['protocol_sha256']==digest(ROOT/'research/findings/v0.50D/frozen_protocol.json'),'Protocol link');require(not d['independent_test'] and not d['automatic_promotion'] and not p['backbone_training_participants_verified'],'Overclaim flag')
    a,b=verify_metrics()
    print(f'PUBLICATION VERIFY PASS: {len(paths)} file hashes; {a} classification metric checks; {b} summary aggregate checks; {pchecks} provenance checks; {len(retired)} retirement paths absent')
    return dict(file_hashes=len(paths),classification_checks=a,summary_checks=b,provenance_checks=pchecks,retired=len(retired))
if __name__=='__main__':verify()
