import sys,unittest,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from actionlens import learned_v480 as v
from actionlens.epic_actions import Action

def fixture():
    d={};labels={};gt={}
    for n,vid in enumerate(('P21_01','P22_01','P23_01','P24_01','P25_01')):
        r=[];ys=[]
        for i,w in enumerate(v.cache.grid(12,1.)):
            y=i%2;p=[0.]*397;p[y]=.30;p[1-y]=.70;p[97]=1.;q=p.copy();q[y]=.90;q[1-y]=.10;r.append({'interval':list(w),'probabilities':[p,q,q]});ys.append(y*300)
        d[vid]=v.features(r,12);labels[vid]=np.array(ys);gt[vid]=[Action(vid,str(i),float(i),float(i+1),'v','n',i%2,0) for i in range(12)]
    return d,labels,gt
class TestLearned(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d,cls.y,cls.gt=fixture();cls.held='P21_01'
    def test_grid(self):self.assertEqual(self.d[self.held]['x'].shape,(12,80,9))
    def test_reference_parity(self):
        p=[0.]*397;p[0]=.6;p[1]=.4;p[97]=1.;r=[{'interval':list(w),'probabilities':[p,p,p]} for w in v.cache.grid(5,1.)];d=v.features(r,5);self.assertTrue(np.all(d['ids'][:,0]==0));self.assertTrue(np.allclose(d['base'][:,0],.6))
    def test_no_duplicate_candidates(self):
        d=self.d[self.held];self.assertTrue(all(len(set(row[m]))==m.sum() for row,m in zip(d['ids'],d['mask'])))
    def test_oracle(self):
        o=v.oracle(self.d[self.held],self.y[self.held]);self.assertEqual(o['candidate_union_oracle'],12);self.assertEqual(o['action_topk']['50'],12)
    def test_fold_exclusion(self):
        f=v.outer_fold(self.d,self.y,self.held);self.assertNotIn(self.held,f['training']);self.assertTrue(all(self.held not in x['training'] and self.held!=x['validation'] and x['validation'] not in x['training'] for x in f['inner_folds']))
    def test_heldout_label_mutation(self):
        f=v.outer_fold(self.d,self.y,self.held);y=dict(self.y);y[self.held]=np.full(12,900);self.assertEqual(f,v.outer_fold(self.d,y,self.held))
    def test_deterministic(self):self.assertEqual(v.outer_fold(self.d,self.y,self.held),v.outer_fold(self.d,self.y,self.held))
    def test_fixed_macro(self):
        a=v.class_metrics([0,0,1],[0,2,1]);self.assertEqual(a['gt_classes'],2);self.assertAlmostEqual(a['macro_f1'],5/6);self.assertEqual(a['predictions_outside_gt_classes'],1)
    def test_confidence_metrics(self):
        a=v.confidence_metrics([1,0],[.9,.1]);self.assertEqual(a['correctness_auroc'],1);self.assertEqual(a['correctness_average_precision'],1);self.assertAlmostEqual(a['brier'],.01)
    def test_ties(self):
        a=v.confidence_metrics([1,0,1,0],[.5]*4);self.assertEqual(a['correctness_auroc'],.5);self.assertEqual(a['correctness_average_precision'],.5)
    def test_degenerate(self):self.assertIsNone(v.confidence_metrics([1,1],[.9,.8])['correctness_auroc'])
    def test_calibration(self):
        w=v.calibrator([.1,.2,.8,.9],[0,0,1,1]);s=v.calibrated(np.array([.1,.9]),w);self.assertLess(s[0],s[1]);self.assertTrue(np.all((s>=0)&(s<=1)))
    def test_events(self):
        d=self.d[self.held];a=v.events(d,[0]*12,[.5]*12);self.assertEqual(len(a),1);self.assertEqual(a[0]['end'],12);self.assertEqual(a[0]['confidence'],.5)
    def test_complete_cv_score(self):
        f={'folds':{vid:v.outer_fold(self.d,self.y,vid) for vid in self.d}};r=v.score(self.d,self.y,self.gt,f);self.assertEqual(r['eligible'],60);self.assertEqual(set(r['aggregate']),set(v.METHODS)|{'selected'});self.assertEqual(r['oracle_aggregate']['candidate_union_oracle'],60);self.assertEqual(r['aggregate']['reference']['correct'],0);self.assertEqual(r['aggregate']['selected']['correct'],60)
    def test_complete_artifact_workflow(self):
        import tempfile,json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ann=root/v.ANNOTATION_REL;ann.parent.mkdir(parents=True);ann.write_text('fixture annotations')
            plan={'annotation_sha256':v.file_digest(ann),'cache_hashes':{k:'fixture' for k in self.d}}
            with patch.object(v,'load',return_value=(self.d,self.y,self.gt,plan)),patch.object(v,'VIDEOS',tuple(self.d)):
                result=v.run(root,root/'result')
            score=v.read_json(root/'result/score.json');self.assertEqual(score['frozen_sha256'],v.file_digest(root/'result/frozen.json'));self.assertEqual(result['eligible'],60);self.assertFalse(result['automatic_promotion']);json.dumps(score,allow_nan=False)
    def test_invalid_grid(self):
        with self.assertRaises(ValueError):v.features([],5)
if __name__=='__main__':unittest.main()
