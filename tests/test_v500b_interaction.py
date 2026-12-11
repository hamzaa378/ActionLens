import sys,tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import interaction_v500b as b, advanced_v490 as a, learned_v480 as v
from test_v480_learned import fixture

def box(label='cup',score=.8,bounds=(.4,.4,.6,.6)):
    return {'label':label,'score':score,'box':list(bounds)}
def frames(n=12):
    return [{'time':i,'hands':[[[.5,.5]]*21],'objects':[box()]} for i in range(n)]
def prepared():
    d,y,g=fixture()
    for k in d:
        d[k]=a.prepare(d[k]);d[k]['interaction'],_=b.interaction_features(d[k],frames(),{0:{'key':'mug','instances':['mug']}})
    return d,y,g

class TestInteraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d,cls.y,cls.g=prepared();cls.held=sorted(cls.d)[0];cls.train=sorted(cls.d)[1:];cls.model=b.fit(cls.d,cls.y,cls.train)
    def test_alias(self):self.assertEqual(b.vocabulary({0:{'key':'mug'}})['cup'],{0})
    def test_nms(self):self.assertEqual(len(b.clean([box(),box(score=.5),box('knife'),box('person')])),2)
    def test_background_penalty(self):self.assertGreater(b.near(box()['box'],frames(1)[0]['hands']),b.near([0,0,1,1],frames(1)[0]['hands']))
    def test_spatial(self):
        r=b.spatial(frames(2));self.assertGreater(r[0]['objects'][0]['near'],0);self.assertEqual(r[0]['objects'][0]['persistent'],0);self.assertGreater(r[1]['objects'][0]['persistent'],0);self.assertEqual(r[1]['objects'][0]['co_motion'],0)
    def test_missing_hands(self):
        f=frames(1);f[0]['hands']=[];self.assertEqual(b.spatial(f)[0]['objects'][0]['near'],0)
    def test_grid_rejection(self):
        f=frames(2);f[1]['time']=9
        with self.assertRaises(ValueError):b.spatial(f)
    def test_shapes(self):self.assertEqual(self.d[self.held]['interaction'].shape,(12,80,7));self.assertTrue(np.isfinite(b.design(self.d[self.held],True)).all())
    def test_factor_parity(self):
        p=b.predict(self.d[self.held],self.model);q=a.predict(self.d[self.held],a.fit(self.d,self.y,self.train));
        for k in ('reference','equal_scale','factorized'):self.assertTrue(np.array_equal(p[k][0],q[k][0]));self.assertTrue(np.allclose(p[k][1],q[k][1]))
    def test_zero_residual_exact(self):
        d=self.d[self.held];z=b.factor_scores(d,self.model);p,s=b.guarded(d,z,np.zeros(b.design(d,True).shape[-1]),True,.6,0,False);r=np.arange(len(z));j=z.argmax(1);self.assertTrue(np.array_equal(p,d['ids'][r,j]));self.assertTrue(np.array_equal(s,v.softmax(z)[r,j]))
    def test_strict_guard(self):
        d=self.d[self.held];z=b.factor_scores(d,self.model);p,s=b.guarded(d,z,np.ones(b.design(d,True).shape[-1]),True,-1,0,False);self.assertTrue(np.array_equal(p,d['ids'][np.arange(len(z)),z.argmax(1)]))
    def test_supported_change(self):
        d=dict(self.d[self.held]);d['interaction']=np.zeros_like(d['interaction']);r=np.arange(len(d['ids']));d['interaction'][r,1,1]=1.;d['interaction'][r,1,0]=1.;z=np.full(d['ids'].shape,-1e9);z[:,0]=0;z[:,1]=-.1;coef=np.zeros(b.design(d,True).shape[-1]);coef[36+1]=.5
        p,_=b.guarded(d,z,coef,True,.35,.06,True);self.assertTrue(np.array_equal(p,d['ids'][:,1]));d['interaction'][:]=0;p,_=b.guarded(d,z,coef,True,.35,.06,True);self.assertTrue(np.array_equal(p,d['ids'][:,0]))
    def test_pairs_and_prediction(self):
        self.assertTrue(all(sum(n.values())>0 for n in self.model['pairs'].values()));pred=b.predict(self.d[self.held],self.model);self.assertEqual(set(pred),set(b.METHODS));self.assertTrue(all(np.isfinite(s).all() and ((s>=0)&(s<=1)).all() for p,s in pred.values()))
    def test_leakage(self):
        f=b.outer(self.d,self.y,self.g,self.held,{});y=dict(self.y);y[self.held]=np.full(12,900);g=dict(self.g);g[self.held]=[];self.assertEqual(f,b.outer(self.d,y,g,self.held,{}))
    def test_cv(self):
        memo={};f={'folds':{k:b.outer(self.d,self.y,self.g,k,memo) for k in self.d}};r=b.score(self.d,self.y,self.g,f);self.assertEqual(len(memo),15);self.assertEqual(r['eligible'],60);self.assertEqual(r['aggregate']['equal_scale']['correct'],60);self.assertEqual(r['aggregate']['factorized']['changed_vs_factorized'],0);json.dumps(r,allow_nan=False)
    def test_acquisition_queue(self):
        d=self.d[self.held];p,s=b.predict(d,self.model)['factorized'];q=b.acquisition_queue(d,{'labels':p,'confidence':s},3);self.assertLessEqual(len(q),3);self.assertTrue(all(abs(x['frame_second']-y['frame_second'])>=3 for i,x in enumerate(q) for y in q[i+1:]));self.assertEqual(q,b.acquisition_queue(d,{'labels':p,'confidence':s},3));self.assertEqual(b.acquisition_queue(d,{'labels':p,'confidence':s},0),[])
    def test_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ann=root/b.ANNOTATION_REL;ann.parent.mkdir(parents=True);ann.write_text('fixture');hashes={}
            for k in self.d:
                f=root/b.det.R/('detections_'+k+'.json');f.parent.mkdir(parents=True,exist_ok=True);f.write_text('fixture');hashes[k]=b.file_digest(f)
            p={'annotation_sha256':b.file_digest(ann),'cache_hashes':{},'detector_hashes':hashes,'vocabulary':['','fixture']}
            with patch.object(b,'load',return_value=(self.d,self.y,self.g,p,{},{})):r=b.run(root,root/'out')
            self.assertEqual(r['eligible'],60);self.assertEqual(b.read_json(root/'out/score.json')['frozen_sha256'],b.file_digest(root/'out/frozen.json'))
if __name__=='__main__':unittest.main()
