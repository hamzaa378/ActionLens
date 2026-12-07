import sys,unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import advanced_v490 as a, learned_v480 as v
from test_v480_learned import fixture

class TestAdvanced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d,cls.y,cls.gt=fixture();cls.d={k:a.prepare(x) for k,x in d.items()};cls.held=sorted(d)[0];cls.train=sorted(d)[1:];cls.model=a.fit(cls.d,cls.y,cls.train)
    def test_expansion(self):self.assertEqual(self.d[self.held]['expanded'].shape,(12,80,33));self.assertTrue(np.isfinite(self.d[self.held]['expanded']).all())
    def test_fit(self):self.assertEqual(set(self.model['training']),set(self.train));self.assertEqual(len(self.model['stumps']),24)
    def test_balancing(self):self.assertAlmostEqual(a.weights(np.ones(4),np.array([0,0,0,300]),True).sum(),1)
    def test_pred(self):
        d=self.d[self.held];p=a.predict(d,self.model);self.assertEqual(set(p),set(a.METHODS));self.assertTrue(np.array_equal(p['reference'][0],d['ids'][:,0]));self.assertTrue(all(((d['ids']==x[:,None])&d['mask']).any(1).all() for x,s in p.values()));self.assertTrue(all(np.isfinite(s).all() and ((s>=0)&(s<=1)).all() for x,s in p.values()))
    def test_baseline_parity(self):
        d=self.d[self.held];p=a.predict(d,self.model);q=v.predict(d,self.model['base']);
        for k in ('reference','equal_scale','learned_compatibility'):self.assertTrue(np.array_equal(p[k][0],q[k][0]));self.assertTrue(np.allclose(p[k][1],q[k][1]))
    def test_sequence(self):
        z=np.array([[0.,-1.],[-.1,0.],[0.,-1.]]);ids=np.tile([0,300],(3,1));m=np.ones_like(ids,dtype=bool);tv=np.zeros((97,97));tv[0,0]=2;tn=np.zeros((300,300));self.assertEqual(a.seq_decode(z,ids,m,[tv,tn]).tolist(),[0,0,0])
    def test_mask(self):
        z=np.array([[0.,5.],[0.,5.]]);ids=np.tile([0,300],(2,1));m=np.tile([True,False],(2,1));self.assertEqual(a.seq_decode(z,ids,m,[np.zeros((97,97)),np.zeros((300,300))]).tolist(),[0,0])
    def test_leakage(self):
        f=a.outer(self.d,self.y,self.gt,self.held,{});y=dict(self.y);y[self.held]=np.full(12,900);g=dict(self.gt);g[self.held]=[];self.assertEqual(f,a.outer(self.d,y,g,self.held,{}));self.assertTrue(all(self.held not in k['training'] and self.held!=k['validation'] for k in f['inner_folds']))
    def test_selection(self):
        f=a.outer(self.d,self.y,self.gt,self.held,{});self.assertEqual(f['selected_method'],max(a.METHODS,key=lambda k:(f['inner_utility'][k],-a.METHODS.index(k))))
    def test_all_folds(self):
        memo={};f={'folds':{k:a.outer(self.d,self.y,self.gt,k,memo) for k in self.d}};self.assertEqual(len(memo),15);r=a.score(self.d,self.y,self.gt,f);self.assertEqual(r['eligible'],60);self.assertEqual(len(r['aggregate']),10);self.assertEqual(r['aggregate']['reference']['correct'],0);self.assertEqual(r['aggregate']['equal_scale']['correct'],60)
    def test_selectivity(self):self.assertEqual(a.selectivity([1,0,1,1],[1,1,0,1],[.9,.2,.1,.8])[0]['accuracy'],1.)
    def test_cache(self):
        p=[0.]*397;p[0]=1.;p[97]=1.;records=[{'interval':list(w),'probabilities':[p,p,p]} for w in v.cache.grid(4,1.)]
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'a.npz';d,h=a.cached_features(records,4,path,{'id':1});self.assertFalse(h);e,h=a.cached_features(records,4,path,{'id':1});self.assertTrue(h);self.assertTrue(np.array_equal(d['x'],e['x']));path.write_bytes(b'bad');_,h=a.cached_features(records,4,path,{'id':1});self.assertFalse(h);_,h=a.cached_features(records,4,path,{'id':2});self.assertFalse(h)
    def test_artifact(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);ann=root/a.ANNOTATION_REL;ann.parent.mkdir(parents=True);ann.write_text('fixture');p={'annotation_sha256':a.file_digest(ann),'cache_hashes':{k:'fixture' for k in self.d}}
            with patch.object(a,'load',return_value=(self.d,self.y,self.gt,p,{k:False for k in self.d})):r=a.run(root,root/'out')
            self.assertEqual(r['unique_training_subsets'],15);self.assertEqual(a.read_json(root/'out/score.json')['frozen_sha256'],a.file_digest(root/'out/frozen.json'));json.dumps(r,allow_nan=False)
if __name__=='__main__':unittest.main()
