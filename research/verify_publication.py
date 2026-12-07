"""Verify the publication snapshot and published aggregate confusion counts."""
import hashlib,json,math
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
def verify():
    manifest=json.loads((ROOT/'PUBLICATION_MANIFEST.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        p=ROOT/row['path']; b=p.read_bytes()
        if len(b)!=row['size_bytes'] or hashlib.sha256(b).hexdigest()!=row['sha256']:
            raise ValueError('Publication hash mismatch: '+row['path'])
    checks=0
    for version in ('0.48.0','0.49.0'):
        score=json.loads((ROOT/f'research/findings/v{version}/native_score.json').read_text(encoding='utf-8'))
        for name, method in score['aggregate'].items():
            for dim in ('action','verb','noun'):
                v=method[dim]; t=Counter();p=Counter();d=Counter()
                for row in v['confusion']:
                    x,y,c=row['truth'],row['prediction'],row['count'];t[x]+=c;p[y]+=c
                    if x==y:d[x]+=c
                n=sum(t.values()); assert n==score['eligible']
                f={x:2*d[x]/(t[x]+p[x]) for x in t}
                values={'accuracy':sum(d.values())/n,'macro_precision':sum(d[x]/p[x] if p[x] else 0 for x in t)/len(t),'macro_recall':sum(d[x]/t[x] for x in t)/len(t),'macro_f1':sum(f.values())/len(t),'weighted_f1':sum(t[x]*f[x] for x in t)/n}
                for key,val in values.items():
                    if not math.isclose(v[key],val,rel_tol=0,abs_tol=1e-10):raise ValueError((version,name,dim,key))
                    checks+=1
    print(f'PUBLICATION VERIFY PASS: {len(manifest["files"])} file hashes; {checks} metric checks')
if __name__=='__main__':verify()
