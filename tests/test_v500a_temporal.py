import sys,tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import temporal_v500a as t, advanced_v490 as a, learned_v480 as v
from test_v480_learned import fixture

def make_fixture():
    d,y,gt=fixture()
    for k in d:
        p=np.zeros((12,3,397),np.float32)
        for i in range(12):
            j=i%2;p[i,0,j]=.3;p[i,0,1-j]=.7;p[i,1:,j]=.9;p[i,1:,1-j]=.1;p[i,:,97]=1.
        d[k]=a.prepare(d[k]);d[k]['p']=p
    return d,y,gt

class TestTemporal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t.setup();cls.d,cls.y,cls.gt=make_fixture();cls.held=sorted(cls.d)[0];cls.train=sorted(cls.d)[1:];cls.model=t.fit(cls.d,cls.y,cls.train,epochs=3)
    def test_marginal_shape(self):
        p=[0.]*397;p[0]=p[97]=1.;self.assertEqual(t.marginals([{'probabilities':[p,p,p]}]).shape,(1,3,397))
    def test_invalid_marginals(self):
        with self.assertRaises(ValueError):t.marginals([{'probabilities':[[0.]*397]*3}])
    def test_architectures(self):
        for net in self.model['models'].values():
            lv,ln,g=net(torch.from_numpy(self.d[self.held]['p']));self.assertEqual(tuple(lv.shape),(12,97));self.assertEqual(tuple(ln.shape),(12,300));self.assertTrue(torch.isfinite(lv).all());self.assertTrue(torch.allclose(g.sum(-1),torch.ones(12,2)))
    def test_short_sequence(self):
        p=torch.from_numpy(self.d[self.held]['p'][:1]);self.assertEqual(tuple(t.Temporal('local_attention')(p)[0].shape),(1,97))
    def test_training_updates(self):
        for net in self.model['models'].values():self.assertTrue(torch.count_nonzero(net.verb.weight)>0)
    def test_full_vocabulary(self):
        pv=np.zeros((1,97));pn=np.zeros((1,300));pv[0,96]=pn[0,299]=1.;ids,s=t.joint_decode(pv,pn,np.zeros(97*300));self.assertEqual(ids.tolist(),[29099]);self.assertGreater(s[0],.999)
    def test_prediction_validity(self):
        p=t.predict(self.d[self.held],self.model);self.assertEqual(set(p),set(t.METHODS));self.assertTrue(all(((x>=0)&(x<97*300)).all() and np.isfinite(s).all() and ((s>=0)&(s<=1)).all() for x,s in p.values()))
    def test_matched_controls(self):
        d=self.d[self.held];p=t.predict(d,self.model);q=a.predict(d,a.fit(self.d,self.y,self.train));
        for k in ('reference','equal_scale','factorized'):self.assertTrue(np.array_equal(p[k][0],q[k][0]));self.assertTrue(np.allclose(p[k][1],q[k][1]))
    def test_cache_recovery(self):
        p=[0.]*397;p[0]=p[97]=1.;r=[{'probabilities':[p,p,p]}];
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'p.npz';x,h=t.full_cache(r,path,{'x':1});self.assertFalse(h);y,h=t.full_cache(r,path,{'x':1});self.assertTrue(h);self.assertTrue(np.array_equal(x,y));path.write_bytes(b'bad');_,h=t.full_cache(r,path,{'x':1});self.assertFalse(h)
    def test_no_heldout_leakage(self):
        f=t.outer(self.d,self.y,self.gt,self.held,{},epochs=2);y=dict(self.y);y[self.held]=np.full(12,900);g=dict(self.gt);g[self.held]=[];self.assertEqual(f,t.outer(self.d,y,g,self.held,{},epochs=2));self.assertTrue(all(self.held not in z['training'] and self.held!=z['validation'] for z in f['inner_folds']))
    def test_complete_cv(self):
        memo={};f={'folds':{k:t.outer(self.d,self.y,self.gt,k,memo,epochs=2) for k in self.d}};r=t.score(self.d,self.y,self.gt,f);self.assertEqual(len(memo),15);self.assertEqual(r['eligible'],60);self.assertEqual(len(r['aggregate']),8);self.assertEqual(r['aggregate']['reference']['correct'],0);self.assertEqual(r['aggregate']['equal_scale']['correct'],60);json.dumps(r,allow_nan=False)
    def test_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ann=root/t.ANNOTATION_REL;ann.parent.mkdir(parents=True);ann.write_text('fixture');p={'annotation_sha256':t.file_digest(ann),'cache_hashes':{k:'fixture' for k in self.d}}
            with patch.object(t,'load',return_value=(self.d,self.y,self.gt,p,{})),patch.object(t,'outer',side_effect=lambda d,y,g,k,m:t_outer(d,y,g,k,m,epochs=2)):
                r=t.run(root,root/'out')
            f=t.read_json(root/'out/frozen.json');self.assertEqual(r['unique_training_subsets'],15);self.assertEqual(len(f['model_hashes']),5);self.assertTrue(all(t.file_digest(root/'out'/k)==h for k,h in f['model_hashes'].items()));self.assertEqual(t.read_json(root/'out/score.json')['frozen_sha256'],t.file_digest(root/'out/frozen.json'))
t_outer=t.outer
if __name__=='__main__':unittest.main()
