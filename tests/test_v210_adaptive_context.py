import unittest,sys,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for name in ('src','scripts','tests'):sys.path.insert(0,str(ROOT/name))
from actionlens.adaptive_context_v210 import *
from test_v200_temporal_context import row
import numpy as np

def dist(v,n):
    x=[0.]*397;x[v]=1.;x[97+n]=1.;return x
class AdaptiveTests(unittest.TestCase):
    def test_invalid_pid(self):
        for pid in ('P01','P05','P06','../P02'):
            with self.assertRaises(ImprovementError):target(ROOT,pid)
    def test_valid_path(self):self.assertEqual(target(ROOT,'P02').name,'adaptive_P02.json')
    def test_stable_gate(self):self.assertTrue(gate([row(0),row(1),row(2)],1))
    def test_edge_gate(self):self.assertFalse(gate([row()],0))
    def test_disagreement_gate(self):self.assertFalse(gate([row(),row(1,first=(1,1)),row(2)],1))
    def test_distributions(self):self.assertEqual(len(probabilities([dist(0,0)]*3)),3)
    def test_invalid_shapes(self):
        for bad in ([],[[]]*3,[dist(0,0)]*2):
            with self.assertRaises(ImprovementError):probabilities(bad)
    def test_invalid_values(self):
        for val in (float('nan'),float('inf'),-1,2,0):
            x=dist(0,0);x[0]=val
            with self.assertRaises(ImprovementError):probabilities([x]*3)
    def test_joint_normalized(self):self.assertAlmostEqual(joint(probabilities([dist(0,0)]*3)[0]).sum(),1.)
    def test_weights_normalized(self):
        for w in RULES.values():self.assertAlmostEqual(sum(w),1.)
    def test_top5(self):self.assertEqual(top5(joint(probabilities([dist(96,299)]*3)[0]))[0],{'verb_class':96,'noun_class':299,'confidence':1.})
    def test_missing_cache(self):
        with self.assertRaises(ImprovementError):generate([row()],[])
    def test_strategies(self):
        rows,count=generate([row()],[[dist(0,0),dist(1,1),dist(1,1)]])
        self.assertEqual(set(rows),set(old.STRATEGIES+STRATEGIES));self.assertEqual(count,0)
        self.assertEqual(rows['long_weighted'][0]['verb_class'],0);self.assertEqual(rows['adaptive'][0]['verb_class'],1)
        self.assertEqual((rows['asymmetric'][0]['verb_class'],rows['asymmetric'][0]['noun_class']),(0,1))
    def test_stability_preserves_long(self):
        rows,count=generate([row(0),row(1),row(2)],[[dist(0,0),dist(1,1),dist(1,1)]]*3)
        self.assertEqual(count,1);self.assertEqual(rows['adaptive'][1]['verb_class'],0)
    def test_anchor_preserved(self):
        r=row();rows,_=generate([r],[[dist(0,0)]*3]);self.assertTrue(all(x[0]['window_end']==r['window_end'] for x in rows.values()))
    def test_duration_sum(self):
        r={'metrics':{k:{'duration_strata':{'lt_2s':{'support':2,'baseline_correct':0,'candidate_correct':1}}} for k in old.STRATEGIES}}
        self.assertEqual(duration_summary([r,r])['replay']['lt_2s']['support'],4)
if __name__=='__main__':unittest.main()
